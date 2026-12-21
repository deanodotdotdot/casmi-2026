"""The isomer re-ranking stage (pipeline/isomer_rank/): the formula-only score by hand on a tiny list (the class counts, q, an
empty class, in_library never read), ties, the cosine against the archive's cosine_exact, the library score's
mean-over-spectra rule, the 0.7 rule, hide files, every status and the fallback, the ranked/v1 schemas and order, the
reference file built from a tiny cleaned table (and refused when the table's key is not the competition's), the
weights shipped as code, submission.check on each refusal, the whole chain (pipeline/run.py and pipeline/submission.py)
on a tiny spectra file, index and reference, each stage also run on its own, and the formula-only set's run-time modules
imported and run with RDKit, scipy and torch blocked.

The ranker and the evidence terms (the second half; the tests that need the checkpoint skip without build/isomer_rank/ranker/final30.pt): the port
held to the archive's code (spectrum and structure embeddings bit for bit, the fingerprints, the adduct-weighted cosine,
the structure digest, the adduct table), the spectra reaching the model as the archive's run-time path fed them from a
raw file, the cosine term by hand (dedupe, the spectra with peaks, an unparsable SMILES), the stage's sets of weights,
the cosine cache read in place of computing (equal output) and refused for other inputs, the inputs the ranker cannot read
(spectra without a usable precursor or a finite embedding left out; a molecule without any cosine scored by the
formula-only set's weights;
no finite embedding refused), RDKit used by the fingerprints alone with scipy blocked, the joint adduct-weight fit's
gradient, the fit with a cosine split by the ranker's exposure and with a repeated key left out, a cosine cache of any
candidate list, and the notebook's offline install path."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from clean.adducts import precursor_mz
from pipeline.paths import INPUTS  # noqa: E402
from pipeline import run as P
from pipeline import submission
from pipeline.formula import rules as R
from pipeline.formula_to_isomer import index as X
from pipeline.formula_to_isomer import stage as S
from pipeline.formula_to_isomer import structures as T
from pipeline.isomer_rank import cosine as C
from pipeline.isomer_rank import fit as FIT
from pipeline.isomer_rank import reference as REF
from pipeline.isomer_rank import score as SC
from pipeline.isomer_rank import stage as IR
from pipeline.isomer_rank import weights as W

ROOT = Path(__file__).resolve().parents[2]
GLACIER_CKPT = INPUTS / "glacier" / "glacier_msg.ckpt"  # GLACIER's release checkpoint (pipeline/glacier/bulk.py install), in the shared inputs (pipeline/paths.py)
QUIET = {"log": lambda *a: None}
PROTON = 1.007276


def ion(formula: str) -> float:
    return float(R.mass_of(R.parse_formula(formula)[None, :])[0]) + PROTON


# ------------------------------------------------------------------------------------------------------- the score

def test_the_score_by_hand():
    """Two molecules: the first with 3 annotated and 2 PubChem-only candidates, the second with PubChem-only ones only
    (an empty annotated class). in_library alone does not annotate."""
    flags = {f: np.zeros(7, bool) for f in SC.ANNOTATION_FLAGS}
    flags["in_coconut"][0] = flags["hmdb"][1] = flags["lipidmaps"][2] = True
    ann = SC.annotated(flags)
    assert ann.tolist() == [True, True, True, False, False, False, False]
    mol = np.array([0, 0, 0, 0, 0, 1, 1])
    llr = np.array([1.0, 0.5, 0.0, 1.0, 0.0, 2.0, 1.0])
    pmid = np.array([0, 9, 99, 0, 0, 0, 1])
    patent = np.array([0, 0, 1, 0, 3, 0, 0])
    a, lam, q = 2.0, 0.1, 1 / 3
    t = SC.terms(ann, mol, llr, pmid, patent, a, lam, q)
    cls = [np.log(2 / 3 / 3)] * 3 + [np.log(1 / 3 / 2)] * 2 + [np.log(1 / 3 / 2)] * 2  # molecule 1: its two share q
    pop = np.log1p(pmid) + np.log1p(patent)
    assert np.allclose(t["prior"], np.array(cls) + lam * pop) and np.allclose(t["formula"], a * llr)
    assert np.allclose(t["score"], t["prior"] + t["formula"]) and t["spectral"] is None
    assert SC.Q == pytest.approx(1 / 3) and "in_library" not in SC.ANNOTATION_FLAGS
    assert set(SC.ANNOTATION_FLAGS) == set(X.FLAGS) - {"in_library"}
    # q moves the classes against each other: at q = 0.5 an annotated candidate starts log(2 / 3) above at molecule 0
    t5 = SC.class_term(ann, mol, 0.5)
    assert t5[0] - t5[3] == pytest.approx(np.log(0.5 / 3) - np.log(0.5 / 2))
    # per-molecule weights
    t2 = SC.terms(ann, mol, llr, pmid, patent, np.array([2.0, 3.0]), np.array([0.1, 0.0]), q)
    assert t2["formula"][5] == pytest.approx(6.0) and t2["prior"][6] == pytest.approx(np.log(1 / 6))
    with pytest.raises(ValueError):
        SC.class_term(ann, mol, 1.5)


def test_the_organism_prior_spreads_each_class_share_by_organisms():
    """score.class_term with a spread: exponent 0 is the class term as before; with exponent 1 each class keeps its
    share of the molecule and divides it in proportion to 1 + n_taxa; score.terms refuses an exponent without n_taxa."""
    ann = np.array([1, 1, 1, 0, 0, 1, 0], bool)
    mol = np.array([0, 0, 0, 0, 0, 1, 1])
    nt = np.array([0, 3, 7, 0, 2, 5, 0])
    assert SC.organism_spread(nt, 0.0, mol) is None
    assert np.allclose(SC.class_term(ann, mol, 1 / 3, spread=np.ones(7)), SC.class_term(ann, mol, 1 / 3))
    c = SC.class_term(ann, mol, 1 / 3, spread=SC.organism_spread(nt, 1.0, mol))
    for m in (0, 1):
        for cls, share in ((True, 2 / 3), (False, 1 / 3)):
            sel = (mol == m) & (ann == cls)
            assert np.exp(c[sel]).sum() == pytest.approx(share)
            assert np.allclose(np.exp(c[sel]) / np.exp(c[sel]).sum(), (1 + nt[sel]) / (1 + nt[sel]).sum())
    per_mol = SC.organism_spread(nt, np.array([1.0, 0.0]), mol)
    assert np.allclose(per_mol[mol == 1], 1.0) and per_mol[2] == pytest.approx(8.0)
    t = SC.terms(ann, mol, np.zeros(7), np.zeros(7), np.zeros(7), 1.0, 0.0, 1 / 3, n_taxa=nt, organism=1.0)
    assert np.allclose(t["prior"], c)
    with pytest.raises(ValueError, match="needs the candidates' n_taxa"):
        SC.terms(ann, mol, np.zeros(7), np.zeros(7), np.zeros(7), 1.0, 0.0, 1 / 3, organism=1.0)


def test_ties_fall_to_the_formula_rank_then_the_contract_order():
    mol = np.array([0, 0, 0, 0, 1, 1])
    s = np.array([1.0, 2.0, 2.0, 2.0, 0.0, 0.0])
    fr = np.array([1, 2, 1, 1, 3, 1])
    perm, promoted = SC.order(mol, s, fr)
    assert perm.tolist() == [2, 3, 1, 0, 5, 4] and not promoted.any()


def test_the_library_rule():
    """Candidates at 0.7 or more first, by the cosine; everything else by the score, whatever its cosine."""
    mol = np.zeros(6, int)
    s = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.0])
    fr = np.ones(6, int)
    lib = np.array([np.nan, 0.69, 0.70, np.nan, 0.95, 0.70])
    perm, promoted = SC.order(mol, s, fr, lib)
    assert promoted.tolist() == [False, False, True, False, True, True]
    assert perm.tolist() == [4, 2, 5, 0, 1, 3]  # 0.95, then the two at 0.70 by score; then the rest by score
    perm2, _ = SC.order(mol, s, fr, lib, cutoff=0.5)
    assert perm2.tolist() == [4, 2, 5, 1, 0, 3]


# ------------------------------------------------------------------------------------------------------ the cosine

def test_the_cosine_is_the_archives():
    from predict.search import cosine_exact  # the archived reference measure (tests only)
    rng = np.random.default_rng(0)
    for _ in range(400):
        na, nb = rng.integers(0, 40, 2)
        base = np.sort(rng.uniform(50, 400, max(na, nb, 1)))
        am = np.sort(base[:na] + rng.normal(0, 0.006, na))
        bm = np.sort(base[:nb] + rng.normal(0, 0.006, nb))
        if na > 5:  # a cluster of close peaks: one-to-one matching matters
            am = np.sort(np.r_[am, am[:4] + 0.004])
        ai, bi = rng.uniform(0.001, 1, len(am)), rng.uniform(0.001, 1, len(bm))
        assert C.cosine(am, ai, bm, bi) == pytest.approx(cosine_exact(am, ai, bm, bi), abs=1e-12)
    # the tolerance is the archive's comparison exactly, and each peak is used once
    assert C.cosine([100.0], [1.0], [100.01], [1.0]) == pytest.approx(cosine_exact(np.array([100.0]), np.array([1.0]), np.array([100.01]), np.array([1.0])))
    assert C.cosine([100.0], [1.0], [100.0101], [1.0]) == 0.0
    assert C.cosine([100.0, 100.004], [1.0, 1.0], [100.002], [1.0]) == pytest.approx(1 / np.sqrt(2))
    assert C.cosine([], [], [100.0], [1.0]) == 0.0
    # the batch function equals the single one
    qm, qi = np.array([100.0, 150.0, 90.0, 91.0]), np.array([1.0, 0.5, 1.0, 0.2])
    rm, ri = np.array([100.002, 150.0, 91.005]), np.array([0.3, 1.0, 1.0])
    got = C.pair_cosines(np.array([0, 1, 0]), np.array([0, 1, 1]), qm, qi, np.array([0, 2, 4]), rm, ri, np.array([0, 2, 3]))
    assert got == pytest.approx([C.cosine(qm[:2], qi[:2], rm[:2], ri[:2]), C.cosine(qm[2:], qi[2:], rm[2:], ri[2:]), C.cosine(qm[:2], qi[:2], rm[2:], ri[2:])])


# ----------------------------------------------------------------------------------------------- a tiny reference

P1 = [(ion("C2H2O"), 1.0), (ion("CH2O2"), 0.5)]  # the fragments of acetic acid in the run test's spectra file


def obs(i: int) -> str:
    return f"{i:020d}"


def reference_rows():
    acid, formate, caffeine = "CC(=O)O", "COC=O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
    return [  # (smiles, adduct, peaks)
        (acid, "[M+H]+", P1),                              # 0: the query's own peaks: cosine 1
        (acid, "[M+H]+", P1[:1]),                          # 1: one of them: 1 / sqrt(1.5)
        (acid, "[M-H]-", P1[:1]),                          # 2: the same under [M-H]-
        (formate, "[M+H]+", [(ion("CH2O2"), 1.0)]),        # 3: methyl formate: 0.5 ** 0.5 / 1.5 ** 0.5
        (caffeine, "[M+H]+", [(195.0877, 1.0)]),           # 4: a key no candidate has
    ]


def write_table(path: Path, rows, key=T.competition_key) -> Path:
    recs = [{"molecule_key": key(s), "normalized_smiles": s, "adduct": a, "observation_key": obs(i), "precursor_mz": 100.0,
             "ms2_mzs": [m for m, _ in p], "ms2_normalized_intensities": [x for _, x in p]} for i, (s, a, p) in enumerate(rows)]
    pd.DataFrame(recs).to_parquet(path, index=False)
    return path


@pytest.fixture(scope="module")
def tiny_reference(tmp_path_factory):
    d = tmp_path_factory.mktemp("isomer_rank")
    rec = REF.build(write_table(d / "table.parquet", reference_rows()), d / "reference", key_check=0, processes=1, **QUIET)
    return d / "reference", rec


def test_the_reference_file(tiny_reference, tmp_path):
    path, rec = tiny_reference
    assert rec["key"]["checked"] == rec["key"]["distinct_smiles"] == 3 and rec["key"]["differ"] == 0
    assert rec["counts"]["spectra"] == 5 and rec["counts"]["keys"] == 3 and rec["counts"]["groups"] == 4
    ref = REF.Reference(path)
    acid = T.competition_key("CC(=O)O")
    k = ref.key_index([acid, "NOSUCHKEYXXXXX", T.competition_key("COC=O")])
    assert k[1] == -1 and k[0] >= 0 and k[2] >= 0
    start, stop = ref.groups([k[0], k[0], k[2], -1], [ref.adduct_code["[M+H]+"], ref.adduct_code["[M-H]-"], ref.adduct_code["[M-H]-"], 0])
    assert (stop - start).tolist() == [2, 1, 0, 0]
    assert sorted(ref.spectra_of_observation_keys([obs(1), obs(0), "x" * 20]).tolist())[0] == -1
    assert set(np.asarray(ref.spectrum_observation_key)[ref.spectra_of_observation_keys([obs(1), obs(0)])].tolist()) == {obs(1).encode(), obs(0).encode()}
    # a table whose key is not the competition's is refused
    with pytest.raises(RuntimeError, match="differs from competition_key"):
        REF.build(write_table(tmp_path / "bad.parquet", reference_rows()[:2], key=lambda s: "AAAAAAAAAAAAAA"), tmp_path / "bad", key_check=0, processes=1, **QUIET)
    assert not (tmp_path / "bad" / REF.RECORD_FILE).exists()


def spectra_of(rows):
    """The stage's flat query spectra from (molecule code, adduct, peaks)."""
    lens = [len(p) for _, _, p in rows]
    return {"mol": np.array([m for m, _, _ in rows], np.int64), "adduct": [a for _, a, _ in rows], "off": np.r_[0, np.cumsum(lens)].astype(np.int64),
            "mz": np.array([m for _, _, p in rows for m, _ in p], float), "it": np.array([x for _, _, p in rows for _, x in p], float)}


def test_the_library_score_is_a_mean_over_spectra(tiny_reference):
    """Per query spectrum with a reference of the candidate under its own adduct, the best cosine over those
    references; the mean over such spectra. A cosine of 0 counts (an unrelated spectrum, an empty one); a spectrum
    without a reference under its adduct is left out."""
    path, _ = tiny_reference
    ref = REF.Reference(path)
    keys = ref.key_index([T.competition_key("CC(=O)O"), T.competition_key("COC=O"), T.competition_key("OCC=O")])
    mol = np.array([0, 0, 0])
    spectra = spectra_of([(0, "[M+H]+", P1), (0, "[M+H]+", [(300.0, 1.0)]), (0, "[M-H]-", P1), (0, "[M+Na]+", P1), (0, "[M+H]+", [])])
    lib, n, _ = IR.library_cosines(ref, mol, keys, spectra, None, **QUIET)
    r = 1 / np.sqrt(1.5)
    assert lib[0] == pytest.approx((1.0 + 0.0 + r + 0.0) / 4) and n[0] == 4  # [M+Na]+ has no reference: left out
    assert lib[1] == pytest.approx((np.sqrt(0.5) / np.sqrt(1.5) + 0 + 0) / 3) and n[1] == 3  # [M+H]+ only
    assert np.isnan(lib[2]) and n[2] == 0  # glycolaldehyde has no reference
    # hiding: the query's own spectrum (row 0) hidden for molecule 0 leaves the partial one
    hidden = np.array([0 * ref.n + int(ref.spectra_of_observation_keys([obs(0)])[0])])
    lib2, _, info = IR.library_cosines(ref, mol, keys, spectra, hidden, **QUIET)
    assert lib2[0] == pytest.approx((r + 0 + r + 0) / 4) and info["counts"]["reference_pairs_hidden"] == 3  # three [M+H]+ query spectra
    # every acetic acid spectrum hidden: no library cosine at all
    every = np.sort(ref.spectra_of_observation_keys([obs(0), obs(1), obs(2)]))
    lib3, n3, _ = IR.library_cosines(ref, mol, keys, spectra, every, **QUIET)
    assert np.isnan(lib3[0]) and n3[0] == 0 and lib3[1] == pytest.approx(lib[1])
    # the dev diagnoses' options: a mask hiding spectra from every molecule, and the best spectrum in place of the mean
    mask = np.ones(ref.n, bool)
    mask[ref.spectra_of_observation_keys([obs(0)])] = False
    lib4, _, info4 = IR.library_cosines(ref, mol, keys, spectra, None, visible=mask, **QUIET)
    assert lib4[0] == pytest.approx(lib2[0]) and info4["counts"]["reference_pairs_hidden_from_every_molecule"] == 3
    lib5, n5, _ = IR.library_cosines(ref, mol, keys, spectra, None, combine="max", **QUIET)
    assert lib5[0] == pytest.approx(1.0) and lib5[1] == pytest.approx(np.sqrt(0.5) / np.sqrt(1.5)) and n5[0] == 4


# ----------------------------------------------------------------------------------------------- the chain, tiny

LIST = [  # (smiles, tier, cid, pmid_count, patent_count, n_taxa, flags set): the run test's known structures
    ("CC(=O)O", "B", 176, 10, 5, 0, {"in_norman"}),
    ("COC=O", "B", 7865, 1, 0, 0, set()),
    ("OCC=O", "B", 756, 0, 0, 0, set()),
    ("Oc1ccccn1", "B", 8871, 3, 0, 0, set()),
    ("C[N+](C)(C)C", "B", 14798, 0, 0, 0, {"in_library"}),   # in_library alone: PubChem-only for the score
    ("CCN(C)C", "B", 11723, 0, 0, 0, set()),
]
SPECTRA = [  # (molecule_id, formula, fragment ions as formulas of the neutral fragment)
    ("m1", "C2H4O2", ["C2H2O", "CH2O2"]),          # acetic acid: three known structures, two with reference spectra
    ("m2", "C4H11N", ["C3H7N", "CH3N"]),           # two known structures
    ("m3", "C5H5NO", None),                         # no peaks: no usable spectrum
    ("m4", "C8H10N4O2", ["C6H7N3O", "C5H5N3"]),     # caffeine: no formula with a known structure
    ("m5", "C5H5NO", ["C4H5N", "C5H3N"]),          # one known structure
    ("m6", "C2H4O2", ["C2H2O"]),                    # excluded
]


def write_list(path):
    recs = [{"molecule_key": "LISTKEY", "smiles": s, "exact_mass": float(i), "tier": tier, "cid": cid, "pmid_count": p, "patent_count": q,
             "n_taxa": n, **{f: f in flags for f in X.FLAGS}} for i, (s, tier, cid, p, q, n, flags) in enumerate(LIST)]
    schema = pa.schema([("molecule_key", pa.large_string()), ("smiles", pa.large_string()), ("exact_mass", pa.float64()), ("tier", pa.string()),
                        ("cid", pa.int64()), ("pmid_count", pa.int32()), ("patent_count", pa.int32()), ("n_taxa", pa.int32()), *[(f, pa.bool_()) for f in X.FLAGS]])
    pq.write_table(pa.Table.from_pylist(recs, schema=schema), path)
    return path


def write_spectra(path: Path) -> Path:
    rows = []
    for i, (m, f, frags) in enumerate(SPECTRA):
        mz = [ion(x) for x in frags] if frags else []
        rows.append({"molecule_id": m, "spectrum_id": f"s{i}", "ms2_mzs": mz, "ms2_normalized_intensities": [1.0 / (j + 1) for j in range(len(mz))],
                     "adduct": "[M+H]+", "precursor_mz": precursor_mz(float(R.mass_of(R.parse_formula(f)[None, :])[0]), "[M+H]+")})
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


@pytest.fixture(scope="module")
def tiny_chain(tmp_path_factory, tiny_reference):
    d = tmp_path_factory.mktemp("chain")
    X.build(write_list(d / "list.parquet"), d / "index", processes=1, chunk_rows=100, **QUIET)
    spectra = write_spectra(d / "spectra.parquet")
    (d / "exclude.txt").write_text("m6\n")
    recs = P.run(spectra, d / "run", index=d / "index", exclude=d / "exclude.txt", processes=1, spectra_state="cleaned", reference=tiny_reference[0], weights="formula-only", **QUIET)
    return d, spectra, recs


def test_the_chain_ranks_library_hits_first(tiny_chain, tiny_reference):
    d, spectra, recs = tiny_chain
    assert list(recs) == ["spectra", "formula", "formula_rank", "formula_to_isomer", "isomer_rank"]
    r = IR.read_ranked(d / "run" / "isomer_rank").to_pandas()
    m1 = r[r.molecule_id == "m1"].set_index("key")
    acid, formate, glycol = (T.competition_key(s) for s in ("CC(=O)O", "COC=O", "OCC=O"))
    assert m1.index[0] == acid and m1.loc[acid, "promoted"] and m1.loc[acid, "library_cosine"] == pytest.approx(1.0)
    assert m1.loc[formate, "library_cosine"] == pytest.approx(np.sqrt(0.5) / np.sqrt(1.5)) and not m1.loc[formate, "promoted"]
    assert np.isnan(m1.loc[glycol, "library_cosine"]) and m1.loc[glycol, "library_spectra"] == 0
    assert r.spectral.isna().all() and (r.source == "index").all()
    assert np.allclose(r.score, r.prior + r.formula)
    m = pd.read_parquet(d / "run" / "isomer_rank" / "molecules.parquet")
    assert m.molecule_id.tolist() == pd.read_parquet(d / "run" / "formula_to_isomer" / "molecules.parquet").molecule_id.tolist()
    m = m.set_index("molecule_id")
    assert m.isomer_status.to_dict() == {"m1": "short", "m2": "short", "m3": "no_usable_spectrum", "m4": "none_known", "m5": "short"}
    assert m.status.to_dict() == {"m1": "ranked", "m2": "ranked", "m3": "fallback", "m4": "fallback", "m5": "ranked"}
    assert m.n_candidates.to_dict() == {"m1": 3, "m2": 2, "m3": 0, "m4": 0, "m5": 1}
    assert m.n_guesses.to_dict() == {"m1": 3, "m2": 2, "m3": 1, "m4": 1, "m5": 1}
    assert m.loc["m1", "n_with_reference"] == 2 and m.loc["m1", "n_promoted"] == 1 and m.n_promoted.sum() == 1
    rec = recs["isomer_rank"]
    assert rec["contract"] == "ranked/v4" and rec["config"]["weights_set"] == "formula-only" and rec["config"]["q"] == pytest.approx(1 / 3)
    assert rec["config"]["weights"]["a"] == W.COMBINER["formula-only"]["a"] and rec["input"]["hide"].startswith("none") and rec["input"]["spectra_checked_against_the_chain"]
    assert recs["spectra"]["config"]["state"] == "cleaned" and rec["input"]["spectra"] == str(spectra.resolve())
    assert rec["counts"]["molecules_by_status"] == {"ranked": 3, "fallback": 2} and rec["counts"]["duplicate_keys_dropped"] == 0


def test_the_contract(tiny_chain):
    d, _, _ = tiny_chain
    out = d / "run" / "isomer_rank"
    assert pq.read_schema(out / "ranked.parquet").remove_metadata() == IR.RANKED_SCHEMA
    assert pq.read_schema(out / "molecules.parquet").remove_metadata() == IR.MOLECULE_SCHEMA
    r = pq.read_table(out / "ranked.parquet").to_pandas()
    assert r.molecule_id.tolist() == sorted(r.molecule_id) and (r.groupby("molecule_id")["rank"].apply(lambda x: x.tolist() == list(range(1, len(x) + 1)))).all()
    assert json.loads((out / "record.json").read_text())["outputs"] == list(IR.OUTPUTS)
    # read_ranked refuses a list out of order and a key twice
    bad = pq.read_table(out / "ranked.parquet").to_pandas()
    (d / "bad").mkdir(exist_ok=True)
    (d / "bad" / "record.json").write_text("{}")
    pq.write_table(pa.Table.from_pandas(bad.iloc[::-1], schema=IR.RANKED_SCHEMA, preserve_index=False), d / "bad" / "ranked.parquet")
    with pytest.raises(ValueError):
        IR.read_ranked(d / "bad")
    twice = pd.concat([bad.iloc[:1], bad.iloc[:1].assign(rank=2)])
    pq.write_table(pa.Table.from_pandas(twice, schema=IR.RANKED_SCHEMA, preserve_index=False), d / "bad" / "ranked.parquet")
    with pytest.raises(ValueError):
        IR.read_ranked(d / "bad")


def test_the_stage_on_its_own_and_its_options(tiny_chain, tiny_reference, tmp_path):
    """From the isomer stage's directory alone it writes what run.py wrote; --keep cuts; no library promotes nothing; a
    hide file hides; weights per molecule are read and checked against q; the spectra state is required."""
    d, spectra, _ = tiny_chain
    cand = d / "run" / "formula_to_isomer"
    IR.run(cand, d / "run" / "spectra", tmp_path / "again", tiny_reference[0], weights="formula-only", **QUIET)
    for f in ("ranked.parquet", "molecules.parquet"):
        pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "again" / f), pd.read_parquet(d / "run" / "isomer_rank" / f))
    one = IR.run(cand, spectra, tmp_path / "one", tiny_reference[0], keep=1, weights="formula-only", **QUIET)
    assert one["counts"]["rows_written"] == 3
    nolib = IR.run(cand, spectra, tmp_path / "nolib", None, weights="formula-only", **QUIET)
    r = pd.read_parquet(tmp_path / "nolib" / "ranked.parquet")
    assert not r.promoted.any() and r.library_cosine.isna().all() and nolib["input"]["reference"] is None
    pd.DataFrame({"molecule_id": ["m1", "m1"], "observation_key": [obs(0), obs(1)]}).to_parquet(tmp_path / "hide.parquet", index=False)
    hid = IR.run(cand, spectra, tmp_path / "hid", tiny_reference[0], hide=tmp_path / "hide.parquet", weights="formula-only", **QUIET)
    r = pd.read_parquet(tmp_path / "hid" / "ranked.parquet").set_index("key")
    assert np.isnan(r.loc[T.competition_key("CC(=O)O"), "library_cosine"]) and not r.promoted.any()
    assert hid["input"]["hide"]["pairs_hidden"] == 2
    w = pd.DataFrame({"molecule_id": ["m1", "m2", "m3", "m4", "m5"], "a": [0.0, 1, 1, 1, 1], "lambda": [5.0, 0, 0, 0, 0], "q": 0.5})
    w.to_parquet(tmp_path / "w.parquet", index=False)
    IR.run(cand, spectra, tmp_path / "w", None, weights=tmp_path / "w.parquet", q=0.5, **QUIET)
    r = pd.read_parquet(tmp_path / "w" / "ranked.parquet")
    assert r[r.molecule_id == "m1"].formula.eq(0).all()  # a = 0 for m1
    with pytest.raises(ValueError, match="fitted at q"):
        IR.run(cand, spectra, tmp_path / "w2", None, weights=tmp_path / "w.parquet", **QUIET)
    # a spectra file other than the one the chain read is refused (here: one molecule's rows left out)
    pd.read_parquet(spectra).query("molecule_id != 'm2'").to_parquet(tmp_path / "fewer.parquet", index=False)
    with pytest.raises(ValueError, match="not the spectra file the chain read"):
        IR.run(cand, tmp_path / "fewer.parquet", tmp_path / "y", None, weights="formula-only", **QUIET)
    # without the chain's hash in the candidates' record (an older output), a file without a molecule's rows is refused all the same
    old = tmp_path / "old_candidates"
    old.mkdir()
    for f in ("candidates.parquet", "molecules.parquet"):
        (old / f).write_bytes((cand / f).read_bytes())
    rec = json.loads((cand / "record.json").read_text())
    del rec["input"]["spectra_sha256"]
    (old / "record.json").write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="holds no spectrum"):
        IR.run(old, tmp_path / "fewer.parquet", tmp_path / "y", None, weights="formula-only", **QUIET)


def test_the_ranking_stage_reads_spectra_as_given(tiny_chain, tmp_path):
    """The stage cleans nothing: peaks are read as they are (sorted if they are not, never rescaled); adduct spellings
    are normalised."""
    d, spectra, _ = tiny_chain
    t = pd.read_parquet(spectra)
    t.loc[t.molecule_id == "m1", "ms2_normalized_intensities"] = t.loc[t.molecule_id == "m1", "ms2_normalized_intensities"].map(lambda x: [y * 1000 for y in x])
    t.loc[t.molecule_id == "m1", "adduct"] = "[M+H]"  # a spelling norm_adduct maps
    t.to_parquet(tmp_path / "raw.parquet", index=False)
    got = IR.read_spectra(tmp_path / "raw.parquet", ["m1", "m2", "m3", "m4", "m5"])
    assert got["it"].max() == 1000.0 and got["adduct"][0] == "[M+H]+" and got["counts"]["empty"] == 1 and len(got["mol"]) == 5
    assert got["counts"]["sorted_here"] == 2 and all((np.diff(got["mz"][a:b]) >= 0).all() for a, b in zip(got["off"][:-1], got["off"][1:]))


def test_a_raw_file_is_cleaned_once_and_every_stage_reads_it(tiny_chain, tiny_reference, tmp_path, monkeypatch):
    """pipeline/run.py with --spectra-state raw: the spectra step calls clean_peaks once per spectrum with peaks and no
    stage cleans again; the formula enumerator, the scorer, the isomer stage and the ranking stage all read the step's
    cleaned file. A raw file that differs from the tiny chain's cleaned one only by its scale, its peak order and a
    peak above the precursor ranks exactly as that one does."""
    from clean.peaks import clean_peaks
    from pipeline.spectra import stage as SP
    d, spectra, chain = tiny_chain
    t = pd.read_parquet(spectra)
    t["ms2_mzs"] = [list(x)[::-1] + ([500.0] if len(x) else []) for x in t.ms2_mzs]  # reversed, and a peak above precursor + 2 Da
    t["ms2_normalized_intensities"] = [[y * 1000 for y in list(x)[::-1]] + ([3000.0] if len(x) else []) for x in t.ms2_normalized_intensities]
    raw = tmp_path / "raw.parquet"
    t.to_parquet(raw, index=False)
    calls = []

    def counted(*a, **k):
        calls.append(1)
        return clean_peaks(*a, **k)
    monkeypatch.setattr(SP, "clean_peaks", counted)
    recs = P.run(raw, tmp_path / "run", index=d / "index", exclude=d / "exclude.txt", processes=1, spectra_state="raw", reference=tiny_reference[0], weights="formula-only", **QUIET)
    assert len(calls) == int((t.ms2_mzs.map(len) > 0).sum()) == 5  # once per spectrum with peaks, by the spectra step alone
    sp = recs["spectra"]
    assert sp["output"]["written"] and sp["counts"]["changed_by_cleaning"] == 5 and sp["input"]["sha256"] == IR.sha256(raw)
    cleaned = tmp_path / "run" / "spectra" / "spectra.parquet"
    assert sp["output"]["sha256"] == IR.sha256(cleaned) != IR.sha256(raw)
    for stage in ("formula", "formula_rank", "formula_to_isomer", "isomer_rank"):
        assert recs[stage]["input"]["spectra_sha256"] == sp["output"]["sha256"], stage
        assert recs[stage]["input"]["spectra"] == str(cleaned), stage
    c = pd.read_parquet(cleaned)
    for (_, r), (_, x) in zip(c.iterrows(), t.iterrows()):
        want = clean_peaks(np.asarray(x.ms2_mzs, float), np.asarray(x.ms2_normalized_intensities, float), x.precursor_mz) if len(x.ms2_mzs) else None
        assert (len(r.ms2_mzs) == 0) if want is None else (np.array_equal(r.ms2_mzs, want[0]) and np.array_equal(r.ms2_normalized_intensities, want[1]))
        assert r.molecule_id == x.molecule_id and r.adduct == x.adduct and r.precursor_mz == x.precursor_mz
    for f in ("ranked.parquet", "molecules.parquet"):
        pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "run" / "isomer_rank" / f), pd.read_parquet(d / "run" / "isomer_rank" / f))
    # no other run-time module cleans spectra
    # pipeline/evaluation builds evaluation datasets offline (its twin test compares spectra the library's way); no stage
    # or run.py calls it, so it is not part of the runtime this guard covers
    runtime = [f for f in (ROOT / "pipeline").rglob("*.py") if not f.is_relative_to(ROOT / "pipeline" / "tests") and not f.is_relative_to(ROOT / "pipeline" / "results")
               and not f.is_relative_to(ROOT / "pipeline" / "evaluation")]
    assert [f.relative_to(ROOT).as_posix() for f in runtime if "clean_peaks" in f.read_text()] == ["pipeline/spectra/stage.py"]


# ------------------------------------------------------------------------------------------------- the submission

def test_the_submission(tiny_chain, tiny_reference, tmp_path):
    d, spectra, _ = tiny_chain
    csv = submission.run(spectra, tmp_path / "sub", index=d / "index", processes=1, reference=tiny_reference[0], weights="formula-only", **QUIET)
    s = pd.read_csv(csv).set_index("molecule_id").smiles
    assert s["m1"].split(";")[0] == "CC(=O)O" and s["m3"] == s["m4"] == submission.FALLBACK and len(s) == 6
    r = pd.read_parquet(tmp_path / "sub" / "isomer_rank" / "ranked.parquet")
    assert s["m2"].split(";") == r[r.molecule_id == "m2"].smiles.tolist()
    g = submission.guesses(tmp_path / "sub" / "isomer_rank")
    assert g.set_index("molecule_id")["keys"]["m3"] == [submission.FALLBACK_KEY]
    assert T.competition_key(submission.FALLBACK) == submission.FALLBACK_KEY


def test_the_shuffle_probe(tiny_chain, tiny_reference, tmp_path):
    """--shuffle-seed: every molecule keeps its guesses and their keys, paired, in an order the seed and its id fix; a
    correct guess lands on every place equally often, so the expected reciprocal rank is the mean of 1/k."""
    d, spectra, _ = tiny_chain
    submission.run(spectra, tmp_path / "sub", index=d / "index", processes=1, reference=tiny_reference[0], weights="formula-only", **QUIET)
    plain = submission.guesses(tmp_path / "sub" / "isomer_rank").set_index("molecule_id")
    a, b, c = (submission.guesses(tmp_path / "sub" / "isomer_rank", shuffle_seed=s).set_index("molecule_id") for s in (0, 0, 1))
    assert a.equals(b) and not a.smiles.equals(c.smiles) and not a.smiles.equals(plain.smiles)
    for m in plain.index:
        pairs = lambda g: list(zip(g.smiles[m].split(";"), g["keys"][m]))  # noqa: E731
        assert sorted(pairs(a)) == sorted(pairs(plain)) and sorted(pairs(c)) == sorted(pairs(plain))
    submission.check(a.reset_index(), spectra)
    assert a.smiles["m3"] == submission.FALLBACK
    items = list(range(25))
    place = np.array([submission.shuffled(f"m{i}", items, 0).index(0) for i in range(20000)])
    assert np.bincount(place, minlength=25).min() > 650 and abs((1 / (place + 1)).mean() - (1 / np.arange(1, 26)).mean()) < 0.004
    csv = submission.run(spectra, tmp_path / "probe", index=d / "index", processes=1, reference=tiny_reference[0], weights="formula-only", shuffle_seed=0, **QUIET)
    assert pd.read_csv(csv).set_index("molecule_id").smiles.equals(a.smiles)


def test_check_refuses(tiny_chain, tmp_path):
    _, spectra, _ = tiny_chain
    ids = ["m1", "m2", "m3", "m4", "m5", "m6"]
    ok = pd.DataFrame({"molecule_id": ids, "smiles": ["CCO"] * 6, "keys": [["K1"]] * 6})
    submission.check(ok, spectra)
    cases = [  # (the submission, what the refusal says)
        (ok.iloc[1:], "rows for the spectra file"),
        (pd.concat([ok, ok.iloc[:1]]), "rows for the spectra file"),  # a molecule twice
        (ok.assign(smiles=["", *ok.smiles[1:]]), "empty or missing cell"),
        (ok.assign(smiles=[np.nan, *ok.smiles[1:]]), "empty or missing cell"),
        (ok.assign(smiles=["CC O", *ok.smiles[1:]]), "whitespace"),
        (ok.assign(smiles=["CCO;;CCN", *ok.smiles[1:]], keys=[["K1", "K2", "K3"], *ok["keys"][1:]]), "empty guess"),
        (ok.assign(smiles=[";".join("C" * (i + 1) + "O" for i in range(26)), *ok.smiles[1:]], keys=[[f"K{i}" for i in range(26)], *ok["keys"][1:]]), "more than 25"),
        (ok.assign(smiles=["CCO;CCO", *ok.smiles[1:]], keys=[["K1", "K2"], *ok["keys"][1:]]), "repeats a SMILES"),
        (ok.assign(smiles=["CCO;OCC", *ok.smiles[1:]], keys=[["K1", "K1"], *ok["keys"][1:]]), "repeats a competition key"),
        (ok.assign(smiles=["CCO;CCN", *ok.smiles[1:]], keys=[["K1"], *ok["keys"][1:]]), "one for one"),  # a ';' inside a guess
        (ok.assign(smiles=["C1CC", *ok.smiles[1:]]), "do not parse"),
    ]
    for bad, match in cases:
        with pytest.raises(ValueError, match=match):
            submission.check(bad, spectra)


def test_the_shipped_weights():
    """weights.py's named sets: formula-only holds a and lambda and no ranker weight; ranker holds b with its
    checkpoint; the default is one of them; each carries its provenance."""
    f = W.COMBINER["formula-only"]
    assert f["q"] == pytest.approx(SC.Q) and f["a"] > 0 and f["lambda"] > 0 and "b" not in f and isinstance(f["provenance"], dict)
    r = W.COMBINER["ranker"]
    assert {"a", "lambda", "b", "q", "adduct_weights", "ranker_sha256"} <= set(r) and r["q"] == pytest.approx(SC.Q) and r["b"] > 0
    assert W.DEFAULT in W.COMBINER and all(isinstance(b.get("provenance"), dict) for b in W.COMBINER.values())
    root = ROOT / "pipeline" / "isomer_rank"
    for path in (*(Path(m.__file__) for m in (IR, SC, C, W, submission)),
                 *(root / f for f in ("contrastive.py", "model.py", "featurise.py", "fingerprint.py", "dreams_layers.py"))):  # what runs on the test reads no answer
        source = path.read_text()
        assert "answers.parquet" not in source and "molecule_key" not in source and "is_answer" not in source, path


BLOCK = """
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("rdkit", "scipy", "torch"):
            raise ImportError("blocked: " + name)
sys.meta_path.insert(0, Block())
sys.path.insert(0, sys.argv[1])
from pipeline import submission
submission.run(sys.argv[2], sys.argv[3], index=sys.argv[4], processes=1, reference=sys.argv[5], log=lambda *a: None, weights="formula-only")
import pipeline.spectra.stage, pipeline.formula.stage, pipeline.formula_rank.stage, pipeline.formula_to_isomer.stage, pipeline.isomer_rank.stage, pipeline.run
loaded = [m for m in sys.modules if m.split(".")[0] in ("rdkit", "scipy", "torch")]
assert not loaded, loaded
import json
assert json.load(open(sys.argv[3] + "/isomer_rank/record.json"))["config"]["weights_set"] == "formula-only"
print("ok")
"""


def test_the_run_time_modules_need_no_rdkit_scipy_or_torch(tiny_chain, tiny_reference, tmp_path):
    """The set formula-only: the submission end to end in a fresh interpreter with RDKit, scipy and torch blocked, equal to the run
    here."""
    d, spectra, _ = tiny_chain
    r = subprocess.run([sys.executable, "-I", "-c", BLOCK, str(ROOT), str(spectra), str(tmp_path / "blocked"), str(d / "index"), str(tiny_reference[0])],
                       capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-2000:]
    submission.run(spectra, tmp_path / "here", index=d / "index", processes=1, reference=tiny_reference[0], weights="formula-only", **QUIET)
    assert (tmp_path / "blocked" / "submission.csv").read_text() == (tmp_path / "here" / "submission.csv").read_text()


# ================================================================================================= the ranker's cosine

CKPT = INPUTS / "isomer_rank" / "ranker" / "final30.pt"  # the shared inputs' (pipeline/paths.py): the main checkout's from a worktree
needs_checkpoint = pytest.mark.skipif(not CKPT.exists(), reason="the ranker's checkpoint is not installed (pipeline/isomer_rank/contrastive.py install)")
SMILES = ["CC(=O)O", "C[N+](C)(C)C", "OC(=O)c1ccccc1O", "[13CH3]O", "C/C=C/C", "C[C@H](N)C(=O)O", "c1ccc2ccccc2c1", "O=C1NC(=O)C(=O)N1",
          "CCN(CC)CC", "NCCc1c[nH]c2ccc(O)cc12", "CC(=O)[O-]", "not a smiles", "CC(O)=NC"]


def synthetic_spectra(n: int = 7, seed: int = 0) -> dict:
    """Query spectra as the stage reads them: peaks (one with more than 100), precursors, adducts (one outside the
    vocabulary), instrument strings and energies (merged, unknown, empty, above 150 eV)."""
    rng = np.random.default_rng(seed)
    adducts = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+CH2O2-H]-", "[M+X]+", "[M+H]+"][:n]
    instruments = ["timsTOF", None, "LC-ESI-QTOF", "Orbitrap", "something", None, "QTOF"][:n]
    energies = [[20.0, 40.0], None, [], [150.0], [7.5], [np.nan, 35.0], [60.0]][:n]
    mzs, its, prec = [], [], []
    for i in range(n):
        k = [12, 150, 3, 40, 1, 0, 90][i % 7]
        mz = np.sort(rng.uniform(50, 450, k))
        mzs.append(mz)
        its.append(rng.uniform(0.001, 1, k))
        prec.append(float(rng.uniform(300, 500)))
    return {"mz": mzs, "it": its, "precursor": prec, "adduct": adducts, "instrument": instruments, "energies": energies}


@pytest.fixture(scope="module")
def ranker():
    from pipeline.isomer_rank import contrastive
    return contrastive.Ranker(CKPT, threads=4, log=lambda *a: None)


@pytest.fixture(scope="module")
def legacy_model():
    from ranker.model import PairModel  # the archive's class (tests only), reading the same checkpoint
    return PairModel.load(CKPT, "cpu")[0]


@pytest.mark.slow
@needs_checkpoint
def test_the_port_embeds_as_the_archive(ranker, legacy_model):
    """Spectrum and structure embeddings bit for bit, the fingerprints, the float16 rounding, the per-pair cosines, the
    adduct-weighted mean within one float32 step of the archive's BLAS product, the adduct table and the digest."""
    from predict.merge import adduct_weights as legacy_weights, combine, load_params
    from ranker.data import query_batch as legacy_batch
    from ranker.embed import embed_batches, embed_structures, structure_digest
    from ranker.structures import FingerprintSet, fingerprint as legacy_fp
    from pipeline.isomer_rank import contrastive, fingerprint as FPm
    sp = synthetic_spectra()
    ours = ranker.embed_spectra(sp["mz"], sp["it"], sp["precursor"], sp["adduct"], sp["instrument"], sp["energies"], batch_size=3)
    theirs = embed_batches(legacy_model, [legacy_batch(sp["mz"], sp["it"], sp["precursor"], sp["adduct"], sp["instrument"], sp["energies"])], "cpu")
    assert np.array_equal(ours, theirs) and np.allclose(np.linalg.norm(ours, axis=1), 1, atol=1e-5)
    fps = FPm.fingerprints(SMILES, 1)
    for i, s in enumerate(SMILES):
        want = legacy_fp(s)
        assert fps.ok[i] == (want is not None)
        if want is not None:
            assert np.array_equal(fps.idx[fps.offsets[i]:fps.offsets[i + 1]], want[0]) and np.array_equal(fps.cnt[fps.offsets[i]:fps.offsets[i + 1]], want[1])
    keys = [f"K{i}" for i in range(len(SMILES))]
    fs = FingerprintSet.compute(keys, SMILES, 1)
    assert fs.failures == ["K11"] and not fps.ok[11]
    theirs_s = embed_structures(legacy_model, fs, fs.keys).astype(np.float16).astype(np.float32)
    ours_s = ranker.embed_dense(fps.dense())[fps.ok]
    assert np.array_equal(ours_s, theirs_s)
    assert np.array_equal(fps.dense()[fps.ok], fs.dense_rows(np.arange(len(fs.keys))))
    sims = theirs @ theirs_s.T
    assert np.array_equal(ours @ ours_s.T, sims)
    params = load_params()
    assert contrastive.ADDUCT_WEIGHTS == params["adduct_weights"] and contrastive.DEFAULT_ADDUCT_WEIGHT == params["default_adduct_weight"]
    assert params["combine"] == "weighted_mean"
    w = legacy_weights(sp["adduct"], params, log=lambda *a: None)
    assert np.array_equal(contrastive.adduct_weights(sp["adduct"]), w)
    assert np.allclose(contrastive.weighted_mean(sims, w), combine(sims, w), rtol=0, atol=2e-7)
    assert ranker.structure_digest() == structure_digest(legacy_model)
    assert ranker.info()["use_instrument_token"] is False and ranker.info()["condition_mode"] == "additive"


@needs_checkpoint
def test_the_spectra_reach_the_model_as_the_archive_fed_them(ranker, legacy_model, tmp_path):
    """A raw file in test.parquet's schema: the archive's run-time loader (predict/run.py load_views: cleaned once,
    adducts normalised, the file's instrument_type and collision_energy_ev) and this pipeline's (the spectra step, then
    the stage's reader with the ranker's columns) give the model the same inputs: the same embeddings, bit for bit."""
    from predict.run import load_views
    from ranker.data import query_batch as legacy_batch
    from ranker.embed import embed_batches
    from pipeline.isomer_rank import contrastive
    from pipeline.spectra import resolve, stage as SP
    sp = synthetic_spectra()
    rng = np.random.default_rng(1)
    rows = []
    for i in range(len(sp["mz"])):
        mz = list(sp["mz"][i])[::-1] + ([sp["precursor"][i] + 5.0] if len(sp["mz"][i]) else [])  # unsorted, a peak above the precursor
        it = [x * 1000 for x in list(sp["it"][i])[::-1]] + ([50.0] if len(sp["mz"][i]) else [])
        rows.append({"molecule_id": f"m{i % 3}", "spectrum_id": f"s{i}", "ms2_mzs": mz, "ms2_normalized_intensities": it,
                     "adduct": {"[M+H]+": "[M+H]", "[M-H]-": "M-H"}.get(sp["adduct"][i], sp["adduct"][i]), "precursor_mz": sp["precursor"][i],
                     "instrument_type": sp["instrument"][i], "collision_energy_ev": sp["energies"][i], "base_peak_intensity": float(rng.uniform())})
    raw = tmp_path / "raw.parquet"
    pd.DataFrame(rows).to_parquet(raw, index=False)
    _, _, legacy_specs, _ = load_views(raw, cleaned=False)
    ids = sorted(legacy_specs)
    flat = [s for m in ids for s in legacy_specs[m]]
    theirs = embed_batches(legacy_model, [legacy_batch([s["mz"] for s in flat], [s["it"] for s in flat], [s["precursor"] for s in flat],
                                                       [s["adduct"] for s in flat], [s["instrument"] for s in flat], [s["energies"] for s in flat])], "cpu")
    SP.run(raw, tmp_path / "spectra", "raw", log=lambda *a: None)
    spec = IR.read_spectra(resolve(tmp_path / "spectra"), ids, ranker_columns=True)
    assert spec["ranker_columns"] == ["instrument_type", "collision_energy_ev"]
    order = np.argsort(spec["mol"], kind="stable")
    ours = ranker.embed_spectra(*contrastive.query_inputs(spec))[order]
    assert ours.shape == theirs.shape and np.array_equal(ours, theirs)
    # a file without the two columns: unknown energy and instrument, as the archive fed it
    pd.DataFrame(rows).drop(columns=["instrument_type", "collision_energy_ev"]).to_parquet(tmp_path / "bare.parquet", index=False)
    bare = IR.read_spectra(tmp_path / "bare.parquet", ids, ranker_columns=True)
    assert bare["ranker_columns"] == [] and set(bare["energies"]) == {None} and set(bare["instrument"]) == {None}


@needs_checkpoint
def test_the_cosine_term(ranker):
    """contrastive.cosines by hand: each distinct key embedded once, the adduct-weighted mean over the spectra with
    peaks (all of them when none has a peak), NaN for a SMILES that does not parse, the pairs and the blind cosine."""
    from pipeline.isomer_rank import contrastive, fingerprint as FPm
    smiles = ["CC(=O)O", "OC(=O)c1ccccc1O", "not a smiles", "c1ccc2ccccc2c1", "CCN(CC)CC"]
    mol = np.array([0, 0, 0, 1, 1, 2])
    codes = np.array([0, 1, 2, 1, 3, 4])  # key 1 held by molecules 0 and 1
    sp = synthetic_spectra()
    pick = [0, 2, 3, 5, 5]  # molecule 0: [M+H]+ and [M+Na]+; molecule 1: [M+NH4]+ and an empty [M+X]+; molecule 2: the empty one only
    spectra = {"mol": np.array([0, 0, 1, 1, 2]), "adduct": [sp["adduct"][i] for i in pick], "precursor": [sp["precursor"][i] for i in pick],
               "instrument": [sp["instrument"][i] for i in pick], "energies": [sp["energies"][i] for i in pick]}
    lens = [len(sp["mz"][i]) for i in pick]
    spectra.update({"off": np.r_[0, np.cumsum(lens)], "mz": np.concatenate([sp["mz"][i] for i in pick]), "it": np.concatenate([sp["it"][i] for i in pick])})
    v = np.ones(1024, np.float32) / 32.0
    res = contrastive.cosines(ranker, mol, codes, lambda c: [smiles[i] for i in c], spectra, 3, processes=1, pairs=True, blind=v, keys_per_chunk=2,
                              log=lambda *a: None)
    q = ranker.embed_spectra(*contrastive.query_inputs(spectra))
    fps = FPm.fingerprints(smiles, 1)
    e = ranker.embed_dense(fps.dense())
    w = contrastive.adduct_weights(spectra["adduct"])
    assert w.tolist() == pytest.approx([1.0, 0.2, 0.4, 1.0, 1.0])
    want = [(w[0] * (q[0] @ e[0]) + w[1] * (q[1] @ e[0])) / (w[0] + w[1]), (w[0] * (q[0] @ e[1]) + w[1] * (q[1] @ e[1])) / (w[0] + w[1]), np.nan,
            q[2] @ e[1], q[2] @ e[3], q[4] @ e[4]]  # molecule 1: the empty spectrum left out; molecule 2: its only (empty) spectrum used
    assert np.allclose(res["cosine"], want, atol=1e-6, equal_nan=True)
    assert res["counts"]["distinct_keys"] == 5 and res["counts"]["no_fingerprint"] == 1 and res["counts"]["rows_without_cosine"] == 1
    assert res["counts"]["spectra_used"] == 4 and res["counts"]["chunks"] == 3
    assert res["pair_offsets"].tolist() == [0, 2, 4, 6, 8, 10, 11]
    assert np.allclose(res["pair_cosine"][[0, 1, 6, 7]], [q[0] @ e[0], q[1] @ e[0], q[2] @ e[1], q[3] @ e[1]], atol=1e-6)
    assert np.allclose(res["blind"], [e[0] @ v, e[1] @ v, np.nan, e[1] @ v, e[3] @ v, e[4] @ v], atol=1e-6, equal_nan=True)


def ranker_weights(tmp_path, b: float = 2.0, q: float = 1 / 3) -> Path:
    path = tmp_path / "w1.parquet"
    pd.DataFrame({"molecule_id": ["m1", "m2", "m3", "m4", "m5"], "a": 1.0, "lambda": 0.1, "b": b, "q": q}).to_parquet(path, index=False)
    return path


@pytest.mark.slow
@needs_checkpoint
def test_the_ranker_s_cosine_in_the_stage(tiny_chain, tiny_reference, ranker, tmp_path):
    """A weights file with b: the stage writes spectral = b * cosine and adds it to the score; the cosine cache read in
    place of computing gives the same output; a cache of other candidates, and a cache with a weights file without b or
    with the formula-only set, are refused."""
    from pipeline.isomer_rank import cosine_cache as CC
    d, spectra, _ = tiny_chain
    cand = d / "run" / "formula_to_isomer"
    w1 = ranker_weights(tmp_path)
    rec = IR.run(cand, spectra, tmp_path / "t1", tiny_reference[0], weights=w1, ranker=ranker, processes=1, **QUIET)
    r = pd.read_parquet(tmp_path / "t1" / "ranked.parquet")
    assert rec["config"]["configuration"]["scorers"] == ["formula", "cosine"] and rec["input"]["ranker"]["sha256"] == ranker.sha256 and rec["config"]["spectral"]["source"] == "computed"
    assert r.spectral.notna().all() and np.allclose(r.score, r.prior + r.formula + r.spectral)
    assert pq.read_schema(tmp_path / "t1" / "ranked.parquet").remove_metadata() == IR.RANKED_SCHEMA
    assert r[r.molecule_id == "m1"].set_index("key").loc[T.competition_key("CC(=O)O"), "promoted"]  # the library rule is unchanged
    t0 = pd.read_parquet(d / "run" / "isomer_rank" / "ranked.parquet")
    assert set(zip(t0.molecule_id, t0.key)) == set(zip(r.molecule_id, r.key))
    # the dev cache of these candidates, read in place of computing: the same output
    cache = tmp_path / "cache"
    built = CC.build(2, candidates=cand, spectra=spectra, out=cache, ranker=CKPT, threads=2, processes=1, log=lambda *a: None)
    assert built["check"]["combine_of_the_pairs_equals_cosine_npy"]
    rec2 = IR.run(cand, spectra, tmp_path / "t1c", tiny_reference[0], weights=w1, cosines=cache, **QUIET)
    assert rec2["config"]["spectral"]["source"] == "cache"
    # the record names the ranker that was loaded (or whose cosines the cache holds), not a fixed one
    assert CKPT.name in rec["config"]["spectral"]["model"] and CKPT.name in rec2["config"]["spectral"]["model"]
    assert IR.ranker_text({"run": "sim67", "path": "/x/sim67.pt"}) == "the contrastive ranker sim67, sim67.pt (pipeline/isomer_rank/model.py)"
    for f in ("ranked.parquet", "molecules.parquet"):
        pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "t1c" / f), pd.read_parquet(tmp_path / "t1" / f))
    c = CC.Cache(cache)
    table = {"[M+H]+": 0.5}
    mean = c.combine(mean=True)
    assert np.array_equal(c.combine(table), mean) and np.array_equal(c.combine(None), np.asarray(c.cosine))  # one adduct: any weights give the plain mean
    sums, counts = c.adduct_sums(["[M+H]+", "[M-H]-"])
    has = counts.sum(1)[c.row_molecules()] > 0
    assert np.allclose((sums.sum(1) / counts.sum(1)[c.row_molecules()])[has], mean[has], atol=1e-6)
    other = tmp_path / "other_candidates"
    other.mkdir()
    for f in ("molecules.parquet", "record.json"):
        (other / f).write_bytes((cand / f).read_bytes())
    pq.write_table(pq.read_table(cand / "candidates.parquet").slice(1), other / "candidates.parquet")
    with pytest.raises(ValueError, match="other candidates"):
        IR.run(other, spectra, tmp_path / "bad", None, weights=w1, cosines=cache, **QUIET)
    with pytest.raises(ValueError, match="a cosine cache is the ranker's"):  # a weights file without b: the formula fit alone
        IR.run(cand, spectra, tmp_path / "bad", None, weights=formula_weights(tmp_path), cosines=cache, **QUIET)
    with pytest.raises(ValueError, match="a cosine cache is the ranker's"):
        IR.run(cand, spectra, tmp_path / "bad", None, weights="formula-only", cosines=cache, **QUIET)
    from pipeline.isomer_rank import contrastive
    with pytest.raises(ValueError, match="SHA-256"):
        contrastive.Ranker(CKPT, threads=1, expected_sha256="0" * 64, log=lambda *a: None)


def formula_weights(tmp_path) -> Path:
    path = tmp_path / "w0.parquet"
    pd.DataFrame({"molecule_id": ["m1", "m2", "m3", "m4", "m5"], "a": 1.0, "lambda": 0.1, "q": 1 / 3}).to_parquet(path, index=False)
    return path


def unchained(cand: Path, tmp_path: Path) -> Path:
    """A copy of the isomer stage's output without the chain's spectra hash, so that the stage reads another file."""
    out = tmp_path / "unchained"
    out.mkdir(exist_ok=True)
    for f in ("candidates.parquet", "molecules.parquet"):
        (out / f).write_bytes((cand / f).read_bytes())
    rec = json.loads((cand / "record.json").read_text())
    del rec["input"]["spectra_sha256"]
    (out / "record.json").write_text(json.dumps(rec))
    return out


@needs_checkpoint
def test_the_ranker_leaves_out_a_spectrum_it_cannot_read(tiny_chain, tiny_reference, ranker, tmp_path):
    """A spectrum without a usable precursor (null, NaN, zero), which the formula stage also leaves out, is not read by
    the ranker and is counted: the molecule's cosines are those of its other spectra, not lost to a NaN embedding. An
    adduct outside the vocabulary, a null adduct, a NaN or missing energy and an unknown instrument string run."""
    d, spectra, _ = tiny_chain
    cand = unchained(d / "run" / "formula_to_isomer", tmp_path)
    w1 = ranker_weights(tmp_path)
    t = pd.read_parquet(spectra)
    t["instrument_type"] = "timsTOF"
    t["collision_energy_ev"] = [[20.0]] * len(t)
    t.to_parquet(tmp_path / "plain.parquet", index=False)
    m1 = t[t.molecule_id == "m1"].iloc[0].to_dict()
    extra = [{**m1, "spectrum_id": "x1", "precursor_mz": None}, {**m1, "spectrum_id": "x2", "precursor_mz": float("nan")},
             {**m1, "spectrum_id": "x3", "precursor_mz": 0.0}, {**m1, "spectrum_id": "x4", "adduct": "[M+Foo]+"},
             {**m1, "spectrum_id": "x5", "adduct": None}]
    pd.concat([t, pd.DataFrame(extra)], ignore_index=True).to_parquet(tmp_path / "bad.parquet", index=False)
    odd = t.copy()
    odd["collision_energy_ev"] = [None if m == "m1" else [np.nan] if m == "m2" else e for m, e in zip(odd.molecule_id, odd.collision_energy_ev)]
    odd["instrument_type"] = ["an instrument nobody has heard of" if m == "m5" else None if m == "m2" else x for m, x in zip(odd.molecule_id, odd.instrument_type)]
    odd.to_parquet(tmp_path / "odd.parquet", index=False)
    runs = {name: IR.run(cand, tmp_path / f"{name}.parquet", tmp_path / name, tiny_reference[0], weights=w1, ranker=ranker, processes=1, **QUIET)
            for name in ("plain", "bad", "odd")}
    plain, bad = (pd.read_parquet(tmp_path / n / "ranked.parquet").drop(columns=["library_spectra"]) for n in ("plain", "bad"))
    pd.testing.assert_frame_equal(bad, plain)  # the same cosines; only the count of library spectra (the copies' peaks) differs
    assert bad.spectral.notna().all() and (bad[bad.molecule_id == "m1"].spectral != 0).all()
    sp = runs["bad"]["config"]["spectral"]
    assert sp["spectra_counts"]["no_usable_precursor"] == 3 and sp["spectra_counts"]["unknown_adduct"] == 2
    assert sp["molecules_without_a_cosine"] == 0 and sp["counts"]["spectra_without_a_finite_embedding"] == 0
    assert pd.read_parquet(tmp_path / "odd" / "ranked.parquet").spectral.notna().all()


@pytest.mark.slow
@needs_checkpoint
def test_a_molecule_without_a_ranker_cosine_is_scored_by_the_formula_only_weights(tiny_chain, tiny_reference, ranker, tmp_path, monkeypatch):
    """A spectrum whose embedding is not finite is left out of its molecule's mean; a molecule with no finite cosine
    at all is scored by the formula-only set's a and lambda (spectral null) and counted; none finite anywhere raises."""
    d, spectra, _ = tiny_chain
    cand = d / "run" / "formula_to_isomer"
    t = pd.read_parquet(spectra)
    target = float(t[t.molecule_id == "m2"].precursor_mz.iloc[0])
    embed = ranker.embed_spectra

    def nan_for(pick):
        def wrapped(mzs, its, precursors, *rest, **kw):
            out = embed(mzs, its, precursors, *rest, **kw)
            out[[pick(p) for p in precursors]] = np.nan
            return out
        return wrapped
    t1 = IR.run(cand, spectra, tmp_path / "t1", tiny_reference[0], weights="ranker", ranker=ranker, processes=1, **QUIET)
    t0 = IR.run(cand, spectra, tmp_path / "t0", tiny_reference[0], weights="formula-only", **QUIET)
    monkeypatch.setattr(ranker, "embed_spectra", nan_for(lambda p: p == target))
    rec = IR.run(cand, spectra, tmp_path / "m2", tiny_reference[0], weights="ranker", ranker=ranker, processes=1, **QUIET)
    r, r1, r0 = (pd.read_parquet(tmp_path / n / "ranked.parquet") for n in ("m2", "t1", "t0"))
    sp = rec["config"]["spectral"]
    assert sp["molecules_without_a_cosine"] == 1 and sp["molecules_without_a_cosine_examples"] == ["m2"]
    assert sp["counts"]["spectra_without_a_finite_embedding"] == int((t.molecule_id == "m2").sum())
    pd.testing.assert_frame_equal(r[r.molecule_id == "m2"].reset_index(drop=True), r0[r0.molecule_id == "m2"].reset_index(drop=True))  # the formula-only set's rows, spectral null
    pd.testing.assert_frame_equal(r[r.molecule_id != "m2"].reset_index(drop=True), r1[r1.molecule_id != "m2"].reset_index(drop=True))
    assert t1["config"]["spectral"]["molecules_without_a_cosine"] == 0 and t0["config"]["weights_set"] == "formula-only"
    monkeypatch.setattr(ranker, "embed_spectra", nan_for(lambda p: True))
    with pytest.raises(RuntimeError, match="no query spectrum"):
        IR.run(cand, spectra, tmp_path / "all", tiny_reference[0], weights="ranker", ranker=ranker, processes=1, **QUIET)
    # contrastive.cosines on its own: a spectrum with a NaN embedding is left out of the mean, as if it were not there
    from pipeline.isomer_rank import contrastive
    spec = IR.read_spectra(spectra, ["m1", "m2", "m3", "m4", "m5", "m6"], ranker_columns=True)
    q = embed(*contrastive.query_inputs(spec))
    mol, codes = np.array([0, 1, 4]), np.array([0, 1, 2])
    smiles = ["CC(=O)O", "CCN(C)C", "Oc1ccccn1"]
    two = {**spec, "mol": np.r_[spec["mol"], 0], "adduct": spec["adduct"] + ["[M+Na]+"], "off": np.r_[spec["off"], spec["off"][-1] + 1],
           "mz": np.r_[spec["mz"], 100.0], "it": np.r_[spec["it"], 1.0]}  # one more spectrum of m1, with a peak and a NaN embedding
    got = contrastive.cosines(ranker, mol, codes, lambda c: [smiles[i] for i in c], two, 6, processes=1, query_vectors=np.r_[q, np.full((1, q.shape[1]), np.nan, np.float32)],
                              log=lambda *a: None)
    want = contrastive.cosines(ranker, mol, codes, lambda c: [smiles[i] for i in c], spec, 6, processes=1, query_vectors=q, log=lambda *a: None)
    # (within float32 rounding: BLAS may sum a product of another shape in another order)
    assert np.allclose(got["cosine"], want["cosine"], rtol=0, atol=1e-6) and got["counts"]["spectra_without_a_finite_embedding"] == 1


TIER1_BLOCK = """
import sys, traceback
attempts = []
class Guard:
    def find_spec(self, name, path=None, target=None):
        top = name.split(".")[0]
        if top not in ("scipy", "rdkit"):
            return None
        frames = [f.filename for f in traceback.extract_stack()]
        glacier = any("/pipeline/glacier/" in f for f in frames)
        if top == "scipy" and not glacier:  # blocked, not counted: numba probes for it and does without
            raise ImportError("scipy outside GLACIER: " + name)
        if top == "rdkit" and not glacier and not any(f.endswith("pipeline/isomer_rank/fingerprint.py") for f in frames):
            attempts.append(name)
            raise ImportError("rdkit outside the fingerprints and GLACIER: " + name)
sys.meta_path.insert(0, Guard())
sys.path.insert(0, sys.argv[1])
from pipeline import submission
submission.run(sys.argv[2], sys.argv[3], index=sys.argv[4], processes=1, reference=sys.argv[5], log=lambda *a: None, ranker=sys.argv[6], parse_guesses=False,
               weights="ranker-glacier")
assert not attempts, attempts
assert "rdkit" in sys.modules and "torch" in sys.modules and "scipy" in sys.modules  # GLACIER's term ran
print("ok")
"""


@pytest.mark.skipif(not IR.CHECKPOINT.exists() or not GLACIER_CKPT.exists(),
                    reason="the shipped weights' checkpoint or GLACIER's is not installed (contrastive.py install, glacier/bulk.py install)")
@pytest.mark.slow
def test_the_glacier_set_uses_rdkit_to_fingerprint_alone(tiny_chain, tiny_reference, tmp_path):
    """The submission with the set ranker-glacier (the ranker with GLACIER's term; the default until 17 November 2026)
    in a fresh interpreter with RDKit importable only from the fingerprint module and GLACIER, and scipy only from
    GLACIER (the fingerprints and GLACIER in this process: one process): it runs, nothing else asks for either, and
    GLACIER's term is in the output. It runs the checkpoint the shipped weights name (stage.CHECKPOINT), the one the
    stage accepts with them. The default set adds the fragment and analogue terms, which import RDKit themselves."""
    d, spectra, _ = tiny_chain
    r = subprocess.run([sys.executable, "-I", "-c", TIER1_BLOCK, str(ROOT), str(spectra), str(tmp_path / "t1"), str(d / "index"), str(tiny_reference[0]),
                        str(IR.CHECKPOINT)],
                       capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]
    rec = json.loads((tmp_path / "t1" / "isomer_rank" / "record.json").read_text())
    r = pd.read_parquet(tmp_path / "t1" / "isomer_rank" / "ranked.parquet")
    assert rec["config"]["weights_set"] == "ranker-glacier" and r.spectral.notna().all()
    assert rec["config"]["simulated"]["c"] == W.COMBINER["ranker-glacier"]["c"] and rec["config"]["simulated"]["from_the_stores"] == 0
    assert r.simulated.notna().any() and np.allclose(r.score, r.prior + r.formula + r.spectral + r.simulated.fillna(0.0))


def test_the_default_set_follows_the_shipped_weights_and_nothing_falls_back_silently(tiny_chain, monkeypatch, tmp_path):
    """Without --weights the stage runs weights.DEFAULT; an unknown name is refused; a set without the ranker's
    checkpoint stops with what is missing and the set that needs none, and does not fall back to it: a set of one
    checkpoint whose file is missing, and the default set (several checkpoints, read from a directory) given a path
    that is not a directory, which it does not set aside for the installed checkpoints."""
    d, spectra, _ = tiny_chain
    cand = d / "run" / "formula_to_isomer"
    one = "ranker-glacier-fragments-analogues"  # the default until 18 November 2026: one checkpoint
    with pytest.raises(RuntimeError, match=r"needs what this run does not have: the ranker's checkpoint .*no such\.pt.*--weights formula-only"):
        IR.run(cand, spectra, tmp_path / "z", None, weights=one, ranker=tmp_path / "no such.pt", **QUIET)
    with pytest.raises(RuntimeError, match=r"GLACIER's checkpoint .*no glacier\.ckpt.*or stores of its simulations.*--weights formula-only"):
        IR.run(cand, spectra, tmp_path / "z", None, weights=one, ranker=tmp_path / "no such.pt", glacier=tmp_path / "no glacier.ckpt", simulations=[],
               simulation_cache=False, **QUIET)
    assert W.DEFAULT == "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
    with pytest.raises(RuntimeError, match=r"needs what this run does not have: the ranker's checkpoints: the set names several .*no such\.pt is not a directory"):
        IR.run(cand, spectra, tmp_path / "z", None, ranker=tmp_path / "no such.pt", **QUIET)
    assert not (tmp_path / "z" / "record.json").exists()
    with monkeypatch.context() as m:  # no checkpoint named: the installed ones, a directory for a set of several checkpoints and a file for a set of one
        from pipeline.isomer_rank import combiner as CB
        seen = []

        def needs(cfg, ranker, *a, **k):
            seen.append(ranker)
            raise RuntimeError("far enough")
        m.setattr(CB, "needs", needs)
        for name in (None, one):
            with pytest.raises(RuntimeError, match="far enough"):
                IR.run(cand, spectra, tmp_path / "z", None, weights=name, **QUIET)
        assert seen == [IR.RANKER_DIR, IR.CHECKPOINT]
    with pytest.raises(ValueError, match="no set of weights named '1'"):  # the old option's number is not a name
        IR.run(cand, spectra, tmp_path / "y", None, weights="1", **QUIET)
    monkeypatch.setattr(W, "DEFAULT", "formula-only")
    assert IR.run(cand, spectra, tmp_path / "x", None, **QUIET)["config"]["weights_set"] == "formula-only"


def test_the_joint_adduct_fit_has_the_right_gradient():
    """fit.Candidates.fit_adducts' analytic gradient against central differences, on a small random problem."""
    rng = np.random.default_rng(0)
    c = FIT.Candidates.__new__(FIT.Candidates)
    n_mol, per = 4, 9
    c.mol = np.repeat(np.arange(n_mol), per)
    c.n_molecules = n_mol
    c.X = rng.normal(size=(len(c.mol), 2))
    c.annotated = rng.random(len(c.mol)) < 0.3
    k = 4  # three adducts and "every other"
    counts = rng.integers(0, 3, (n_mol, k)).astype(float)
    counts[:, 0] += 1
    sums = rng.uniform(-0.2, 0.8, (len(c.mol), k)) * counts[c.mol]
    c.answers = pd.DataFrame({"code": np.arange(n_mol), "row": np.arange(n_mol) * per + 2, "stratum": ["0", "1-9", "10-99", "100+"], "tier": 2})
    mix = {"0": 0.7, "1-9": 0.2, "10-99": 0.08, "100+": 0.02}
    loss, x0 = c.fit_adducts(np.arange(n_mol), 1 / 3, mix, sums, counts, ["A", "B", "C"], {"a": 0.7, "lambda": 0.2, "b": 3.0, "weights": {"B": 0.5, "C": 1.7}},
                             loss_only=True)
    x = x0 + rng.normal(0, 0.05, len(x0))
    _, g = loss(x)
    num = np.array([(loss(x + h)[0] - loss(x - h)[0]) / 2e-6 for h in np.eye(len(x)) * 1e-6])
    assert np.allclose(g, num, rtol=1e-4, atol=1e-7)


def synthetic_fit_problem(n_mol: int = 400, per: int = 20, b_true: float = 4.0, inflate: float = 2.0, seed: int = 0):
    """A fit.Candidates on random lists whose answers are drawn from the model itself (a = 1, lambda = 0.5, b = b_true,
    q = 1/3), the second half of the molecules marked seen with their cosines multiplied by `inflate` after the draw."""
    rng = np.random.default_rng(seed)
    c = FIT.Candidates.__new__(FIT.Candidates)
    c.mol = np.repeat(np.arange(n_mol), per)
    c.n_molecules = n_mol
    c.X = rng.normal(size=(len(c.mol), 2))
    c.annotated = rng.random(len(c.mol)) < 0.3
    cos = rng.normal(0, 0.3, len(c.mol))
    z = c.X @ np.array([1.0, 0.5]) + b_true * cos + SC.class_term(c.annotated, c.mol, 1 / 3, n_mol)
    p = np.exp(z - z.max())
    rows = np.array([m * per + rng.choice(per, p=p[m * per:(m + 1) * per] / p[m * per:(m + 1) * per].sum()) for m in range(n_mol)])
    seen = c.mol >= n_mol // 2
    cos = np.where(seen, inflate * cos, cos)
    c.answers = pd.DataFrame({"code": np.arange(n_mol), "row": rows, "stratum": "0", "dataset": "synthetic"})
    return c, cos, seen


def test_the_fit_with_a_split_cosine_and_a_repeated_key():
    """fit.Candidates.fit with `split`: equal to the one-weight fit when no row is split off; with the seen molecules'
    cosines inflated twofold, b_seen is about half of b and b is about the true weight. A row the stage would not score
    (`keep` False, a repeated key) leaves the fit as it was without that row."""
    c, cos, seen = synthetic_fit_problem()
    mix = {"0": 1.0, "1-9": 0.0, "10-99": 0.0, "100+": 0.0}
    mols = np.arange(c.n_molecules)
    one = c.fit(mols[: c.n_molecules // 2], 1 / 3, mix, cos)
    none_split = c.fit(mols[: c.n_molecules // 2], 1 / 3, mix, cos, np.zeros(len(cos), bool))
    assert all(abs(one[k] - none_split[k]) < 1e-3 for k in ("a", "lambda", "b")) and abs(none_split["b_seen"]) < 1e-3
    split = c.fit(mols, 1 / 3, mix, cos, seen)
    assert abs(split["b"] - 4.0) < 1.0 and abs(split["b_seen"] - split["b"] / 2) < 0.6 and split["by_dataset"] == {"synthetic": c.n_molecules}
    # a repeated row of molecule 0 (not its answer), left out by keep: the fit is unchanged
    r0 = int(c.answers.row[0])
    dup = 1 if r0 != 1 else 2
    d = FIT.Candidates.__new__(FIT.Candidates)
    order = np.r_[np.arange(dup + 1), dup, np.arange(dup + 1, len(c.mol))]
    d.mol, d.X, d.annotated, d.n_molecules = c.mol[order], c.X[order], c.annotated[order], c.n_molecules
    d.keep = np.ones(len(order), bool)
    d.keep[dup + 1] = False
    d.answers = c.answers.assign(row=np.where(c.answers.row > dup, c.answers.row + 1, c.answers.row))
    again = d.fit(mols[:50], 1 / 3, mix, cos[order])
    base = c.fit(mols[:50], 1 / 3, mix, cos)
    assert all(again[k] == base[k] for k in ("a", "lambda", "b", "candidates", "mean_log_probability_of_the_answer"))


def test_the_cosine_cache_without_a_tier_names_its_inputs(tmp_path):
    from pipeline.isomer_rank import cosine_cache as CC
    with pytest.raises(ValueError, match="without a tier"):
        CC.build(None, candidates=tmp_path, out=tmp_path)


def test_the_fragment_term_by_hand():
    """fragment_term.molecule_terms: the likelihood ratio against the mean of the formula's isomers weighted by the centring weights
    (ethyl propanoate and pentanoic acid, C5H10O2), a peak only one explains counting for it and against the other, zero
    for a formula alone in the scope and for an unreadable SMILES, the mean over spectra; the loss term centred within
    the formula; NH3 observed in an [M+H]+ spectrum and not in an [M+NH4]+ one (the adduct's own loss)."""
    from clean.adducts import PROTON as H_PLUS
    from pipeline.isomer_rank import fragment_term as FT
    from pipeline.isomer_rank import fragments as F
    smiles = ["CCOC(=O)CC", "CCCCC(=O)O", "CCCCCCO", "not a smiles"]
    fk = np.array([1, 1, 2, 1])
    score1 = np.array([0.0, 1.0, 0.5, 0.3])
    structs = F.structures(smiles)
    assert structs[3] is None
    prec = float(R.mass_of(R.parse_formula("C5H10O2")[None, :])[0]) + H_PLUS
    # one peak only ethyl propanoate explains, one both explain (chosen with the port's own matching)
    cand = np.sort(np.r_[structs[0].frag, structs[1].frag]) + H_PLUS
    probe = F.spectrum_of(cand, np.ones(len(cand)), prec, "[M+H]+")
    E = F.explain(structs[:2], probe)
    only_a = probe.mz[(E[0] > 0) & (E[1] == 0)][0]
    shared = probe.mz[(E[0] > 0) & (E[1] > 0)][0]
    spectra = [(np.array(sorted([only_a, shared])), np.array([1.0, 0.5] if only_a < shared else [0.5, 1.0]), prec, "[M+H]+")]
    prepared = FT.prepared(spectra)
    frag, loss = FT.molecule_terms(FT.probabilities(score1), fk, structs, prepared)
    sp = prepared[0][0]
    E = F.explain(structs, sp)
    pi = np.exp(score1 - score1.max())
    pi /= pi.sum()
    v = np.array([0, 1])
    wv = pi[v] / pi[v].sum()
    expected = (np.log(FT.EPS + E[v]) - np.log(FT.EPS + wv @ E[v])) @ sp.w
    assert np.allclose(frag[v], expected) and frag[0] > 0 > frag[1] and frag[2] == 0 and frag[3] == 0
    twice, _ = FT.molecule_terms(FT.probabilities(score1), fk, structs, prepared * 2)  # the mean over spectra
    assert np.allclose(twice, frag)
    none, none_loss = FT.molecule_terms(FT.probabilities(score1), fk, structs, [])
    assert not none.any() and not none_loss.any()
    # the loss term: 4-aminobutanol can lose NH3, 3-(methylamino)propanol cannot
    amines = F.structures(["NCCCCO", "CNCCCO"])
    m = float(R.mass_of(R.parse_formula("C4H11NO")[None, :])[0])
    nh3 = 17.026549
    for adduct, carrier, seen in (("[M+H]+", H_PLUS, True), ("[M+NH4]+", H_PLUS + nh3, False)):
        p_mz = m + carrier
        sp_ = [(np.array([40.0, p_mz - nh3]), np.array([0.2, 1.0]), p_mz, adduct)]
        _, lo = FT.molecule_terms(np.ones(2), np.array([7, 7]), amines, FT.prepared(sp_))
        assert (lo[0] > 0 > lo[1]) if seen else np.allclose(lo, 0), (adduct, lo)


@pytest.mark.slow
@needs_checkpoint
def test_the_fragment_terms_in_the_stage(tiny_chain, tiny_reference, ranker, tmp_path, monkeypatch):
    """A set with the fragment terms: score = prior + formula + spectral + fragment, the fragment column f * frag + l *
    loss as fragment_term computes it over the ranker's shortlist; with f = l = 0 the terms are not computed and the
    order and scores are the ranker's; a file with f and not l refused; a set not shipped refused."""
    from pipeline.isomer_rank import fragment_term as FT
    d, spectra, _ = tiny_chain
    cand = d / "run" / "formula_to_isomer"
    w1 = ranker_weights(tmp_path)
    w2 = tmp_path / "w2.parquet"
    pd.read_parquet(w1).assign(f=3.0, l=0.5).to_parquet(w2, index=False)
    w0 = tmp_path / "w2zero.parquet"
    pd.read_parquet(w1).assign(f=0.0, l=0.0).to_parquet(w0, index=False)
    rec = IR.run(cand, spectra, tmp_path / "t2", tiny_reference[0], weights=w2, ranker=ranker, processes=1, **QUIET)
    r = pd.read_parquet(tmp_path / "t2" / "ranked.parquet")
    assert rec["config"]["configuration"]["scorers"] == ["formula", "cosine", "frag", "loss"] and rec["config"]["fragment"]["scope"] == FT.SCOPE
    assert r.fragment.notna().all()
    assert np.allclose(r.score, r.prior + r.formula + r.spectral + r.fragment)
    t1 = IR.run(cand, spectra, tmp_path / "t1", tiny_reference[0], weights=w1, ranker=ranker, processes=1, **QUIET)
    r1 = pd.read_parquet(tmp_path / "t1" / "ranked.parquet")
    assert t1["config"]["fragment"] is None and r1.fragment.isna().all()
    # the fragment column is fragment_term's, on the ranker's scores
    m = r1.molecule_id.map({k: i for i, k in enumerate(sorted(r1.molecule_id.unique()))}).to_numpy()
    o = np.lexsort((r1["rank"].to_numpy(), m))
    sm = r1.smiles.to_numpy()[o]
    spec = IR.read_spectra(spectra, sorted(r1.molecule_id.unique()), ranker_columns=True)
    def spectra_of(i):
        return [(spec["mz"][spec["off"][j]:spec["off"][j + 1]], spec["it"][spec["off"][j]:spec["off"][j + 1]], spec["precursor"][j], spec["adduct"][j])
                for j in np.flatnonzero(spec["mol"] == i)]
    from pipeline.isomer_rank import shortlist as SL
    short = SL.rows(m[o], r1.score.to_numpy()[o], r1.formula_rank.to_numpy()[o], FT.SCOPE)
    frag, loss, _ = FT.terms(m[o], short, SL.centring_weights(m[o], short, r1.score.to_numpy()[o]), r1.formula_key.to_numpy()[o], lambda rows: sm[rows],
                             spectra_of, **QUIET)
    by_key = dict(zip(zip(r1.molecule_id.to_numpy()[o], r1.key.to_numpy()[o]), 3.0 * frag + 0.5 * loss))
    assert np.allclose(r.fragment, [by_key[k] for k in zip(r.molecule_id, r.key)])
    # a weights file that weighs the loss term alone (f = 0): the loss scorer is computed with its set's constants
    pd.read_parquet(w1).assign(f=0.0, l=0.5).to_parquet(tmp_path / "wl.parquet", index=False)
    rl = IR.run(cand, spectra, tmp_path / "loss", tiny_reference[0], weights=tmp_path / "wl.parquet", ranker=ranker, processes=1, **QUIET)
    assert rl["config"]["configuration"]["scorers"] == ["formula", "cosine", "loss"] and rl["config"]["configuration"]["shortlist"] == FT.SCOPE
    by_key = dict(zip(zip(r1.molecule_id.to_numpy()[o], r1.key.to_numpy()[o]), 0.5 * loss))
    rlt = pd.read_parquet(tmp_path / "loss" / "ranked.parquet")
    assert np.allclose(rlt.fragment, [by_key[k] for k in zip(rlt.molecule_id, rlt.key)])
    IR.run(cand, spectra, tmp_path / "t2zero", tiny_reference[0], weights=w0, ranker=ranker, processes=1, **QUIET)
    rz = pd.read_parquet(tmp_path / "t2zero" / "ranked.parquet")
    assert rz[["molecule_id", "key", "rank"]].equals(r1[["molecule_id", "key", "rank"]]) and np.allclose(rz.score, r1.score) and rz.fragment.isna().all()
    pd.read_parquet(w1).assign(f=3.0).to_parquet(tmp_path / "wf.parquet", index=False)
    with pytest.raises(ValueError, match="f and l go together"):
        IR.run(cand, spectra, tmp_path / "bad", None, weights=tmp_path / "wf.parquet", ranker=ranker, **QUIET)
    monkeypatch.setattr(W, "COMBINER", {k: v for k, v in W.COMBINER.items() if k != "ranker-fragments"})
    with pytest.raises(ValueError, match="no set of weights named 'ranker-fragments'"):
        IR.run(cand, spectra, tmp_path / "bad", None, weights="ranker-fragments", ranker=ranker, **QUIET)


@pytest.mark.parametrize("name", ["ranker-fragments", "ranker-fragments-analogues"])
def test_the_shipped_evidence_weights_stand_on_the_shipped_ranker_set(name, monkeypatch):
    """The two fragment sets each hold their own evidence weights (f, l; with the analogue term also an), extend the
    `ranker` set and name the weights of it they were fitted on, the shipped ones; neither names the other. A set fitted
    on other weights of the ranker is refused."""
    from pipeline.isomer_rank import combiner as CB
    block = W.COMBINER[name]
    w = CB.resolve(name)
    names = FIT.EVIDENCE_SETS[name]
    assert all(w[n] == block[n] for n in names) and (w["eps"], w["shortlist"]) == (block["eps"], block["shortlist"])
    assert ("an" in w) == (name == "ranker-fragments-analogues") and block["extends"] == "ranker" and "c" not in w
    assert all(block["fitted_on"][k] == W.COMBINER["ranker"][k] for k in ("a", "lambda", "b", "ranker_sha256"))
    assert (w["a"], w["lambda"], w["b"]) == tuple(W.COMBINER["ranker"][k] for k in ("a", "lambda", "b"))
    import copy
    other = copy.deepcopy(W.COMBINER)
    other[name]["fitted_on"]["b"] = W.COMBINER["ranker"]["b"] + 1.0
    monkeypatch.setattr(W, "COMBINER", other)
    with pytest.raises(ValueError, match="was fitted on other weights of 'ranker'"):
        CB.resolve(name)


@pytest.mark.slow
def test_the_evidence_fit_inside_comparison_sets():
    """fit.comparison_sets keeps, per molecule, the scope candidates of the answer's formula and class, and no set for an
    answer outside the scope or alone in its set; fit.fit_evidence recovers the weights the answers were drawn with, and
    the same weights whatever constant each molecule's formula or class adds to the offset (they cancel inside a set)."""
    rng = np.random.default_rng(0)
    true = {"f": 2.0, "l": 0.5, "an": 1.5}
    frames = []
    for i in range(1500):
        n = 12
        g = pd.DataFrame({"dataset": "d", "molecule_id": f"m{i:04d}", "rank": np.arange(1, n + 1), "key": [f"k{j}" for j in range(n)],
                          "formula_key": np.uint64(2**60) + rng.integers(0, 2, n).astype(np.uint64), "annotated": rng.random(n) < 0.5,
                          "score": rng.normal(0, 1, n), "frag": rng.normal(0, 1, n), "loss": rng.normal(0, 1, n), "ana": rng.normal(0, 1, n)})
        z = g.score + sum(true[k] * g[c] for k, c in FIT.EVIDENCE_TERMS.items())
        same = ((g.formula_key == g.formula_key[0]) & (g.annotated == g.annotated[0])).to_numpy()  # the answer is drawn within row 0's set
        pr = np.where(same, np.exp(z - z[same].max()), 0.0)
        g["is_answer"] = np.arange(n) == rng.choice(n, p=pr / pr.sum())
        frames.append(g)
    d = pd.concat(frames, ignore_index=True)
    no_answer = d.molecule_id == "m0000"
    d.loc[no_answer, "is_answer"] = False
    s = FIT.comparison_sets(d)
    assert "m0000" not in set(s.molecule_id) and s.is_answer.sum() == s.molecule_id.nunique() <= 1499
    a = s[s.is_answer].set_index("molecule_id")
    assert (s.formula_key.to_numpy() == a.formula_key.loc[s.molecule_id].to_numpy()).all() and (s.annotated.to_numpy() == a.annotated.loc[s.molecule_id].to_numpy()).all()
    assert (s.groupby("molecule_id").size() >= 2).all()
    kept = d[~no_answer].merge(d.loc[d.is_answer, ["molecule_id", "formula_key", "annotated"]], on=["molecule_id", "formula_key", "annotated"])
    assert len(s) == int(kept.groupby("molecule_id").key.transform("size").ge(2).sum())
    fit = FIT.fit_evidence(s, FIT.EVIDENCE_SETS["ranker-fragments-analogues"])
    assert fit["converged"] and all(abs(fit[k] - true[k]) < 0.25 for k in true)
    assert fit["within_set"]["mrr"] > fit["within_set_ranker_alone"]["mrr"]
    shifted = s.assign(score=s.score + s.molecule_id.str[1:].astype(int) * 0.37)
    again = FIT.fit_evidence(shifted, FIT.EVIDENCE_SETS["ranker-fragments-analogues"])
    assert all(abs(again[k] - fit[k]) < 1e-3 for k in true)
    two = FIT.fit_evidence(s, FIT.EVIDENCE_SETS["ranker-fragments"])
    assert set(two) >= {"f", "l"} and "an" not in two


def test_the_analogue_term_by_hand():
    """analogue_term.molecule_terms: K = max over the analogues of s^3 * Tanimoto, 1 for the analogue's own key, as a
    ratio against the mean of K over the formula's candidates weighted by the centring weights; zero for a formula alone in the scope, an
    unreadable SMILES, and a molecule without an analogue."""
    from pipeline.isomer_rank import analogue as A
    from pipeline.isomer_rank import analogue_term as AT
    smiles = ["CCCCC(=O)O", "CCOC(=O)CC", "CC(C)CC(=O)O", "c1ccccc1O", "not a smiles"]
    keys = np.array([T.competition_key(x) if x != "not a smiles" else "BADKEYXXXXXXXX" for x in smiles], object)
    fk = np.array([1, 1, 1, 2, 1])
    score2 = np.array([0.5, 0.0, 1.0, 0.2, 0.1])
    fps = [A.fingerprint(x) for x in smiles]
    assert fps[4] is None
    rel = ["CCCCCC(=O)O", "CCCC(=O)O"]  # relatives: hexanoic and butanoic acid
    an = A.Analogues(np.array([T.competition_key(x) for x in rel] + [keys[1]], object), np.arange(3), np.arange(3), np.array([0.9, 0.6, 0.5]),
                     np.array([0.8, 0.5, 0.4]), np.array([0.9, 0.6, 0.5]), np.array([6, 5, 4]), np.array([14.0, -14.0, 0.0]), np.array([False, False, True]))
    afp = np.stack([A.fingerprint(x) for x in rel] + [fps[1]])
    ana = AT.molecule_terms(AT.probabilities(score2), fk, keys, fps, an, afp)
    Tm = A.tanimoto(np.stack(fps[:4]), afp)
    Tm[1, 2] = 1.0  # the candidate whose key is the third analogue's
    K = (Tm * an.sim[None, :] ** 3).max(1)
    pi = np.exp(score2 - score2.max())
    pi /= pi.sum()
    v = np.array([0, 1, 2])
    wv = pi[v] / pi[v].sum()
    assert np.allclose(ana[v], np.log(AT.EPS + K[v]) - np.log(AT.EPS + wv @ K[v]))
    assert ana[3] == 0 and ana[4] == 0 and ana[0] > ana[2]  # the straight-chain acid resembles the relatives most
    assert not AT.molecule_terms(AT.probabilities(score2), fk, keys, fps, A.Analogues.empty(), np.zeros((0, A.N_FP_BYTES), np.uint8)).any()


def test_the_analogue_term_forms_by_hand():
    """analogue_term's forms: the shipped form (named or not) is the shipped term value for value; the substructure
    relation sets T = 1 for a candidate that contains a heavier unknown's lighter analogue (and the reverse for a
    negative shift), on the first k analogues only; topN pools the mean of the N largest s^3 T; modes `mean` averages
    K over the polarities' lists; a bad form is refused; and the new set names its form and resolves."""
    from pipeline.isomer_rank import analogue as A
    from pipeline.isomer_rank import analogue_term as AT
    from pipeline.isomer_rank import combiner as CB
    from pipeline.isomer_rank import weights as W
    smiles = ["CCCCC(=O)OC", "COC(=O)CCCC", "CC(C)CC(=O)OC", "not a smiles"]  # methyl pentanoate (twice, two keys' worth of rows), methyl isovalerate
    keys = np.array(["K1", "K2", "K3", "K4"], object)
    fk = np.array([1, 1, 1, 1])
    fps = [A.fingerprint(x) for x in smiles]
    rel = ["CCCCC(=O)O", "CC(C)CC(=O)O", "CCCCCC(=O)OC"]  # pentanoic acid (+14: contained in the methyl ester), isovaleric acid (+14), methyl hexanoate (-14)
    sim = np.array([0.9, 0.8, 0.7])
    shift = np.array([14.0157, 14.0157, -14.0157])
    an = A.Analogues(np.array(["R1", "R2", "R3"], object), np.arange(3), np.arange(3), sim, sim.copy(), sim.copy(), np.array([6, 5, 4]), shift,
                     np.zeros(3, bool))
    afp = np.stack([A.fingerprint(x) for x in rel])
    centre = np.ones(4)
    shipped = AT.molecule_terms(centre, fk, keys, fps, an, afp)
    assert AT.check_form(None) is None and AT.check_form(dict(AT.SHIPPED_FORM)) is None and AT.check_form({"pool": "max"}) is None
    for bad in ({"pool": "top1"}, {"pool": "mean"}, {"substructure": -1}, {"modes": "best"}, {"depth": 3}, {"substructure": True}):
        with pytest.raises(ValueError):
            AT.check_form(bad)
    form = AT.check_form({"substructure": 2, "pool": "top2"})
    assert form == {"substructure": 2, "pool": "top2", "modes": "pooled"}
    mols = [AT._mol(x) for x in smiles]
    sub = AT.substructure_relation(mols, [AT._mol(x) for x in rel], shift)
    assert sub[0, 0] and sub[1, 0] and not sub[2, 0] and sub[2, 1] and not sub[0, 1] and sub[0, 2] and not sub[3].any()  # the ester holds its acid
    got = AT.molecule_terms(centre, fk, keys, fps, an, afp, form=form, smiles=smiles, analogue_smiles=rel[:2])
    valid = np.array([f is not None for f in fps])
    T = A.tanimoto(np.stack([f if f is not None else np.zeros(A.N_FP_BYTES, np.uint8) for f in fps]), afp)
    T[:, :2] = np.where(sub[:, :2], 1.0, T[:, :2])  # the first two analogues only: the third's relation is not read
    v = np.sort(T * sim[None, :] ** AT.POWER, axis=1)[:, ::-1][:, :2].mean(1)
    v[~valid] = 0.0
    want = np.where(valid, np.log(AT.EPS + v) - np.log(AT.EPS + v[valid].mean()), 0.0)
    assert np.allclose(got, want) and not np.allclose(got, shipped)
    # modes mean: each polarity's list, K averaged over the lists that hold an analogue
    pos = A.Analogues(an.key[:2], an.key_index[:2], an.spectrum[:2], sim[:2], sim[:2], sim[:2], an.matched[:2], shift[:2], an.zero[:2])
    neg = A.Analogues(an.key[2:], an.key_index[2:], an.spectrum[2:], sim[2:], sim[2:], sim[2:], an.matched[2:], shift[2:], an.zero[2:])
    mean = AT.check_form({"substructure": 2, "pool": "top2", "modes": "mean"})
    got_m = AT.molecule_terms(centre, fk, keys, fps, an, afp, form=mean, smiles=smiles, analogue_smiles=rel[:2],
                              by_mode=[(pos, afp[:2]), (neg, afp[2:]), (A.Analogues.empty(), afp[:0])])
    vals = T * sim[None, :] ** AT.POWER
    k_pos = vals[:, :2].mean(1)  # top2 of two analogues: both
    k_neg = vals[:, 2] / 2  # top2 of one analogue: it and a missing 0
    k = (k_pos + k_neg) / 2  # the empty list does not count
    k[~valid] = 0.0
    assert np.allclose(got_m, np.where(valid, np.log(AT.EPS + k) - np.log(AT.EPS + k[valid].mean()), 0.0))
    # the shipped form named explicitly is the shipped term
    assert np.array_equal(AT.molecule_terms(centre, fk, keys, fps, an, afp, form=AT.check_form(dict(AT.SHIPPED_FORM))), shipped)
    # the new set: the default's block with its own f, l, an and form
    new, base = W.COMBINER["ranker-glacier-fragments-analogues-substructure"], W.COMBINER["ranker-glacier-fragments-analogues"]
    assert AT.check_form(new["analogue_form"]) == {"substructure": 5, "pool": "top3", "modes": "pooled"} and "analogue_form" not in base
    assert {k: v for k, v in new.items() if k not in ("f", "l", "an", "analogue_form", "provenance")} == {k: v for k, v in base.items() if k not in ("f", "l", "an", "provenance")}
    cfg = CB.configure("ranker-glacier-fragments-analogues-substructure", ["m"], SC.Q, log=lambda *a: None)
    assert cfg.eps["ana_form"] == AT.check_form(new["analogue_form"]) and "ana_form" not in CB.configure("ranker-glacier-fragments-analogues", ["m"], SC.Q, log=lambda *a: None).eps


@pytest.mark.slow
@needs_checkpoint
def test_the_analogue_term_in_the_stage(tiny_chain, tiny_reference, ranker, tmp_path, monkeypatch):
    """A set with the analogue term: score = prior + formula + spectral + fragment + analogue, the analogue column an *
    ana as analogue_term computes it over the ranker's shortlist from the ranker's score (its table read from a run of
    the ranker's weights equals the stage's, whatever the fragment weights); with an = 0 the term is not computed and
    the order and scores are the fragment set's."""
    from pipeline.isomer_rank import analogue as A
    from pipeline.isomer_rank import analogue_term as AT
    d, spectra, _ = tiny_chain
    cand = d / "run" / "formula_to_isomer"
    ref_dir = tiny_reference[0]
    structures = tmp_path / "structures.parquet"
    A.build_structures(ref_dir.parent / "table.parquet", ref_dir, structures, processes=1, log=lambda *a: None)
    w1 = ranker_weights(tmp_path)
    w = pd.read_parquet(w1).assign(f=3.0, l=0.5)
    w2, w3, w30 = tmp_path / "w2.parquet", tmp_path / "w3.parquet", tmp_path / "w30.parquet"
    w.to_parquet(w2, index=False)
    w.assign(an=2.0).to_parquet(w3, index=False)
    w.assign(an=0.0).to_parquet(w30, index=False)
    kw = {"ranker": ranker, "processes": 1, "analogue_reference": ref_dir, "structures": structures, **QUIET}
    rec = IR.run(cand, spectra, tmp_path / "t3", None, weights=w3, **kw)
    r = pd.read_parquet(tmp_path / "t3" / "ranked.parquet")
    assert rec["config"]["configuration"]["scorers"][-1] == "ana" and rec["config"]["analogue"]["scope"] == AT.SCOPE and r.analogue.notna().all()
    assert np.allclose(r.score, r.prior + r.formula + r.spectral + r.fragment + r.analogue)
    IR.run(cand, spectra, tmp_path / "t2", None, weights=w2, **kw)
    r2 = pd.read_parquet(tmp_path / "t2" / "ranked.parquet")
    assert r2.analogue.isna().all()
    IR.run(cand, spectra, tmp_path / "t1", None, weights=w1, **{k: v for k, v in kw.items() if k not in ("analogue_reference", "structures")})
    t = AT.table(tmp_path / "t1", spectra, ref_dir, structures, **QUIET)
    j = r.merge(t, on=["molecule_id", "key"], how="left").fillna({"ana": 0.0})
    assert np.allclose(j.analogue, 2.0 * j.ana)
    with pytest.raises(ValueError, match="needs a run of the ranker's weights"):
        AT.table(tmp_path / "t2", spectra, ref_dir, structures, **QUIET)
    w.assign(f=9.0, l=0.0, an=2.0).to_parquet(tmp_path / "w3f.parquet", index=False)  # other fragment weights: the same analogue column
    IR.run(cand, spectra, tmp_path / "t3f", None, weights=tmp_path / "w3f.parquet", **kw)
    rf = pd.read_parquet(tmp_path / "t3f" / "ranked.parquet").merge(r[["molecule_id", "key", "analogue"]], on=["molecule_id", "key"], suffixes=("", "_before"))
    assert len(rf) == len(r) and np.allclose(rf.analogue, rf.analogue_before)
    IR.run(cand, spectra, tmp_path / "t30", None, weights=w30, **kw)
    r30 = pd.read_parquet(tmp_path / "t30" / "ranked.parquet")
    assert r30[["molecule_id", "key", "rank"]].equals(r2[["molecule_id", "key", "rank"]]) and np.allclose(r30.score, r2.score) and r30.analogue.isna().all()


@pytest.mark.slow
@needs_checkpoint
def test_the_batch_term_in_the_stage(tiny_chain, tiny_reference, ranker, tmp_path):
    """A weights file with ba (the batch term, batch_term.py): the analogue column is an * ana + ba * batch, batch as
    batch_term.terms computes it from the order of the run without it (the same run at ba = 0, library off), and the
    score is still the sum of the columns; at ba = 0 the term is not computed and the output is the run's without it."""
    from pipeline.isomer_rank import analogue as A
    from pipeline.isomer_rank import batch_term as BT
    d, spectra, _ = tiny_chain
    cand = d / "run" / "formula_to_isomer"
    ref_dir = tiny_reference[0]
    structures = tmp_path / "structures.parquet"
    A.build_structures(ref_dir.parent / "table.parquet", ref_dir, structures, processes=1, log=lambda *a: None)
    w = pd.read_parquet(ranker_weights(tmp_path)).assign(f=3.0, l=0.5, an=2.0)
    w0, wb = tmp_path / "w0.parquet", tmp_path / "wb.parquet"
    w.assign(ba=0.0).to_parquet(w0, index=False)
    w.assign(ba=1.5).to_parquet(wb, index=False)
    kw = {"ranker": ranker, "processes": 1, "analogue_reference": ref_dir, "structures": structures, **QUIET}
    IR.run(cand, spectra, tmp_path / "t0", None, weights=w0, **kw)
    rec = IR.run(cand, spectra, tmp_path / "tb", None, weights=wb, **kw)
    r0 = pd.read_parquet(tmp_path / "t0" / "ranked.parquet")
    rb = pd.read_parquet(tmp_path / "tb" / "ranked.parquet")
    assert "batch" not in json.loads((tmp_path / "t0" / "record.json").read_text())["config"] and rec["config"]["batch"]["ba"] == "per molecule"
    assert rec["config"]["configuration"]["scorers"][-1] == "batch" and np.allclose(rb.score, rb.prior + rb.formula + rb.spectral + rb.fragment + rb.analogue)
    # the term by batch_term from the run without it: its order (library off) and the query spectra
    sp = pd.read_parquet(spectra if spectra.suffix == ".parquet" else spectra / "spectra.parquet")
    ids = sorted(r0.molecule_id.unique())
    code = {m: i for i, m in enumerate(ids)}
    from clean.adducts import norm_adduct
    sp["adduct"] = [norm_adduct(x) for x in sp.adduct]
    qs = A.molecule_spectra(sp)
    term, _ = BT.terms(np.arange(len(r0)), r0.molecule_id.map(code).to_numpy(), len(ids), r0.key.to_numpy(object), r0.formula_key.to_numpy(),
                       lambda rows: r0.smiles.to_numpy(object)[rows], [qs.get(m, []) for m in ids], log=lambda *a: None)
    j = rb.merge(r0.assign(batch=term)[["molecule_id", "key", "analogue", "batch"]], on=["molecule_id", "key"], suffixes=("", "_without"))
    assert len(j) == len(rb) and np.allclose(j.analogue, j.analogue_without + 1.5 * j.batch)


def load_notebook():
    import importlib.util
    spec = importlib.util.spec_from_file_location("kaggle_notebook", ROOT / "pipeline" / "deploy" / "notebook.py")
    nb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nb)  # defines only: the run is under __main__
    return nb


def test_the_notebook_installs_rdkit_offline(tmp_path):
    """The notebook's install path: pip with --no-index from the RDKit wheels (here the system Python's pip, its
    version's wheel, into a directory); the WEIGHTS line kaggle_upload.py sets; the set the notebook runs. Skipped
    without the wheels or a pip."""
    sys.path.insert(0, str(ROOT / "pipeline" / "deploy"))
    import kaggle_upload as K
    nb = load_notebook()
    assert nb.WEIGHTS is None and nb.RDKIT_VERSION == K.RDKIT_VERSION
    assert nb.install_rdkit(tmp_path) == []  # RDKit is importable here: nothing to install
    src = K.notebook_source("ranker")
    assert "\nWEIGHTS = 'ranker'  # set by" in src and "\nSHUFFLE_SEED = None" in src and compile(src, "notebook", "exec")
    probe = K.notebook_source("ranker", 7)
    assert "\nWEIGHTS = 'ranker'  # set by" in probe and "\nSHUFFLE_SEED = 7  # set by" in probe and nb.SHUFFLE_SEED is None and compile(probe, "notebook", "exec")
    assert K.notebook_set(None)["name"] == W.DEFAULT and K.notebook_set("ranker")["b"] == W.COMBINER["ranker"]["b"]
    assert K.notebook_set("ranker-fragments-analogues")["an"] == W.COMBINER["ranker-fragments-analogues"]["an"] and not K.notebook_set("formula-only").get("b")
    py = Path("/usr/bin/python3")
    tag = None
    if py.exists():
        r = subprocess.run([str(py), "-c", "import sys, pip; print(f'cp{sys.version_info[0]}{sys.version_info[1]}')"], capture_output=True, text=True)
        tag = r.stdout.strip() if r.returncode == 0 else None
    wheel = list(K.WHEELS.glob(f"rdkit-{K.RDKIT_VERSION}-{tag}-{tag}-*.whl")) if tag else []
    if not wheel:
        pytest.skip("no system pip, or no RDKit wheel of its Python in build/kaggle/wheels")
    cmd = nb.install_rdkit(K.WHEELS, python=str(py), target=tmp_path / "site")
    assert "--no-index" in cmd and "--find-links" in cmd
    assert (tmp_path / "site" / "rdkit" / "__init__.py").exists()
    assert list((tmp_path / "site").glob(f"rdkit-{K.RDKIT_VERSION}.dist-info"))


def test_the_shipped_weights_name_the_checkpoint_the_stage_runs(tmp_path, monkeypatch):
    """The `ranker` set's ranker_file (written by fit.py --cache-name) sets the stage's default checkpoint, final30.pt
    when it names none; install records another checkpoint beside final30's record; a named cache has its own directory."""
    from pipeline.isomer_rank import FINAL30, RANKER_DIR, contrastive, cosine_cache, shipped_ranker_file
    monkeypatch.setattr(W, "COMBINER", {**W.COMBINER, "ranker": {**W.COMBINER["ranker"], "ranker_file": "other.pt"}})
    assert shipped_ranker_file() == "other.pt"
    monkeypatch.setattr(W, "COMBINER", {**W.COMBINER, "ranker": {k: v for k, v in W.COMBINER["ranker"].items() if k != "ranker_file"}})
    assert shipped_ranker_file() == FINAL30
    assert IR.CHECKPOINT.parent == RANKER_DIR and contrastive.CHECKPOINT == IR.CHECKPOINT
    assert contrastive.record_file(FINAL30) == "record.json" and contrastive.record_file("sim50.pt") == "sim50.record.json"
    assert cosine_cache.cache_dir(1).name == "cosines" and cosine_cache.cache_dir(2, "sim50").name == "cosines_sim50"
    assert FIT.ranker_weights_path(1, "legacy_q33").name == "weights_t1_legacy_q33.parquet"
    assert FIT.ranker_weights_path(1, "legacy_q33", "sim50").name == "weights_t1_legacy_q33_sim50.parquet"
    from pipeline.deploy import kaggle_upload as KU
    assert KU.record_name(FINAL30) == "record.json" and KU.record_name("sim50.pt") == "sim50.record.json"
    monkeypatch.undo()  # the upload script reads weights.py's text; the stage, the module: they name the same checkpoint
    assert KU.checkpoint_name() == shipped_ranker_file()


def test_the_ranker_dataset_holds_the_named_checkpoint_beside_the_wheels(tmp_path, monkeypatch):
    """kaggle_upload.ranker_dir assembles the checkpoint the weights name, its record and the wheels, and checks the
    checkpoint's copy against its install record (a wheel is never taken for the checkpoint)."""
    import hashlib
    from pipeline.deploy import kaggle_upload as KU
    src, out = tmp_path / "ranker", tmp_path / "dataset"
    src.mkdir()
    (src / "x.pt").write_bytes(b"checkpoint bytes")
    sha = hashlib.sha256(b"checkpoint bytes").hexdigest()
    (src / "x.record.json").write_text(json.dumps({"copy": {"sha256": sha}}))
    wheels = [tmp_path / "rdkit-a.whl", tmp_path / "rdkit-b.whl"]
    for w in wheels:
        w.write_bytes(w.name.encode())
    monkeypatch.setattr(KU, "RANKER", src)
    monkeypatch.setattr(KU, "RANKER_DATASET", out)
    monkeypatch.setattr(KU, "wheels", lambda: wheels)
    monkeypatch.setattr(KU, "checkpoint_name", lambda: "x.pt")
    monkeypatch.setattr(KU, "git_commit", lambda: "abc")
    glacier = tmp_path / "glacier_msg.ckpt"
    glacier.write_bytes(b"glacier bytes")
    monkeypatch.setattr(KU, "glacier_files", lambda: {"glacier_msg.ckpt": glacier})  # the weights ship GLACIER's term
    (out).mkdir()
    (out / "final30.pt").write_bytes(b"an old checkpoint")  # left from an earlier version: removed
    assert KU.ranker_dir("ranker") == out  # a set of one checkpoint (the default set names three: test_combined_set.py)
    manifest = json.loads((out / "ranker_manifest.json").read_text())
    assert sorted(manifest["files"]) == ["glacier_msg.ckpt", "ranker_record.json", "rdkit-a.whl", "rdkit-b.whl", "x.pt"] and manifest["files"]["x.pt"]["sha256"] == sha
    assert manifest["files"]["glacier_msg.ckpt"]["sha256"] == hashlib.sha256(b"glacier bytes").hexdigest()
    assert not (out / "final30.pt").exists()
    (src / "x.record.json").write_text(json.dumps({"copy": {"sha256": "0" * 64}}))
    with pytest.raises(SystemExit, match="x.pt is not the installed checkpoint"):
        KU.ranker_dir("ranker")


def test_the_ranker_dataset_takes_glacier_s_release_checkpoint_only(tmp_path, monkeypatch):
    """kaggle_upload.glacier_files: GLACIER's checkpoint when the shipped weights hold its term, refused when its SHA-256
    is not the release checkpoint's."""
    from pipeline.deploy import kaggle_upload as KU
    fake = tmp_path / "glacier_msg.ckpt"
    fake.write_bytes(b"not the release checkpoint")
    monkeypatch.setattr(KU, "GLACIER", fake)
    with pytest.raises(SystemExit, match="not GLACIER's release checkpoint"):
        KU.glacier_files()
    if GLACIER_CKPT.exists():
        monkeypatch.setattr(KU, "GLACIER", GLACIER_CKPT)
        assert KU.glacier_files() == {"glacier_msg.ckpt": GLACIER_CKPT}


# ------------------------------------------------------------------------------------------------------ GLACIER's term

def write_store(directory: Path, sims: dict) -> Path:
    """A store of simulations (the columns simulated.store_lookup reads) holding {smiles: (mz, intensity)}."""
    directory.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"smiles": list(sims), "mz": [list(map(float, v[0])) for v in sims.values()],
                             "intensity": [list(map(float, v[1])) for v in sims.values()]}), directory / "part-00000.parquet")
    return directory


# ------------------------------------------------------------- the four steps: the sets of weights, shortlist, combiner

def glacier_file(tmp_path, c: float = 5.0) -> Path:
    """ranker_weights with GLACIER's weight c: a weights file of the ranker and GLACIER's term."""
    path = tmp_path / f"wg{c}.parquet"
    pd.read_parquet(ranker_weights(tmp_path)).assign(c=c).to_parquet(path, index=False)
    return path


def glacier_setting(monkeypatch, **change) -> None:
    """The shipped set ranker-glacier with some constants changed (its shortlist, its checkpoint's SHA-256)."""
    monkeypatch.setattr(W, "COMBINER", {**W.COMBINER, "ranker-glacier": {**W.COMBINER["ranker-glacier"], **change}})


def test_the_sets_of_weights_are_the_scored_pipelines_and_each_number_is_written_once(monkeypatch):
    """Each shipped set names its scorers by its weights (a weight it does not name is 0, a scorer of weight 0 is not
    computed): formula-only the formula fit; ranker and the cosine; ranker-glacier and GLACIER's cosine on the first
    100; the fragment sets frag and loss (and ana) on the first 100; the default, ranker-glacier-fragments-analogues,
    all of them. A set that extends the ranker's holds
    only its own weights, and a stale one is refused."""
    import copy

    from pipeline.isomer_rank import combiner as CB
    from pipeline.isomer_rank import fragment_term as FT
    ids = ["m1"]
    got = {n: CB.configure(n, ids, 1 / 3, **QUIET) for n in CB.names()}
    R_, F_ = W.COMBINER["ranker"], W.COMBINER["formula-only"]
    assert W.DEFAULT == "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable" and CB.configure(None, ids, 1 / 3, **QUIET).name == W.DEFAULT
    assert got["formula-only"].scorers == ("formula",) and got["formula-only"].weights["formula"] == F_["a"] and got["formula-only"].lam == F_["lambda"]
    assert got["formula-only"].shortlist is None and got["ranker"].scorers == ("formula", "cosine") and got["ranker"].shortlist is None
    g = got["ranker-glacier"]
    assert g.scorers == ("formula", "cosine", "glacier") and (g.weights["formula"], g.weights["cosine"], g.weights["glacier"]) == (R_["a"], R_["b"], W.COMBINER["ranker-glacier"]["c"])
    assert g.weights["frag"] == g.weights["loss"] == g.weights["ana"] == 0.0 and g.lam == R_["lambda"] and g.shortlist == 100
    assert g.glacier["glacier_sha256"] == W.COMBINER["ranker-glacier"]["glacier_sha256"] and not g.shortlisted_first
    assert got["ranker-fragments"].scorers == ("formula", "cosine", "frag", "loss") and got["ranker-fragments"].glacier is None
    a = got["ranker-fragments-analogues"]
    assert a.scorers[-1] == "ana" and a.shortlist == FT.SCOPE and a.eps == {"frag": W.COMBINER[a.name]["eps"], "ana": W.COMBINER[a.name]["analogue_eps"]}
    for name, block in W.COMBINER.items():  # a set that extends another names no weight of it: each number once
        if "extends" in block:
            assert not {"a", "lambda", "b"} & set(block)
    other = copy.deepcopy(W.COMBINER)
    other["ranker-glacier"]["fitted_on"]["b"] = R_["b"] + 1.0
    monkeypatch.setattr(W, "COMBINER", other)
    with pytest.raises(ValueError, match="fit it again"):
        CB.configure("ranker-glacier", ids, 1 / 3, **QUIET)
    assert CB.configure("ranker", ids, 1 / 3, **QUIET).name == "ranker"
    other["ranker-glacier"] = {**W.COMBINER["ranker-glacier"], "fitted_on": {k: R_[k] for k in CB.FITTED_ON}, "c": -1.0}
    with pytest.raises(ValueError, match="negative"):
        CB.configure("ranker-glacier", ids, 1 / 3, **QUIET)


def shipped_sets_copy(monkeypatch, tmp_path) -> Path:
    """A copy of the shipped sets of weights (weight_sets/) that fit.write_weights_py writes to instead."""
    import shutil
    d = tmp_path / "weight_sets"
    shutil.copytree(W.SETS_DIR, d)
    monkeypatch.setattr(W, "SETS_DIR", d)
    return d


def same_files(a: Path, b: Path) -> bool:
    return sorted(p.name for p in a.iterdir()) == sorted(p.name for p in b.iterdir()) and all((a / p.name).read_bytes() == p.read_bytes() for p in b.iterdir())


def test_write_weights_py_reproduces_the_shipped_files(monkeypatch, tmp_path):
    """fit.write_weights_py with no new set leaves the shipped set files byte for byte; a new `ranker` set drops the
    sets fitted on the one it replaces (their files removed), and the default must be among those written."""
    d = shipped_sets_copy(monkeypatch, tmp_path)
    FIT.write_weights_py()
    assert same_files(d, ROOT / "pipeline" / "isomer_rank" / "weight_sets")
    assert W.read_sets(d) == W.COMBINER and W.read_stage(d)["default"] == W.DEFAULT
    new_ranker = {**W.COMBINER["ranker"], "b": W.COMBINER["ranker"]["b"] + 1.0}
    dropped = "ranker-glacier-fragments-analogues"  # fitted on the `ranker` set it replaces (the shipped default is not: it stays)
    with pytest.raises(ValueError, match=f"default set of weights '{dropped}' is not among"):
        FIT.write_weights_py({"ranker": new_ranker}, default=dropped)
    FIT.write_weights_py({"ranker": new_ranker}, default="ranker")
    several = {n for n, b in W.COMBINER.items() if "ranker_files" in b}  # the sets of several checkpoints are not fitted on `ranker`: kept
    kept = {"formula-only", "ranker"} | several | {n for n, b in W.COMBINER.items() if b.get("extends") in several}
    assert set(W.read_sets(d)) == kept and W.read_stage(d)["default"] == "ranker"
    assert not any(b.get("extends") == "ranker" for b in W.read_sets(d).values())
    assert sorted(p.name for p in d.iterdir()) == sorted(["_stage.json", *(f"{n}.json" for n in kept)])


def test_a_fit_of_the_ranker_set_names_the_default_before_it_fits(monkeypatch):
    """fit.py --fit ranker that writes weights.py while the default set extends `ranker` stops before any fit unless
    --default names the default to write (a new ranker set would drop the default at the end, after the records);
    --no-weights-py, a fit that writes no ranker set and a named default go on."""
    import argparse
    base = dict(fit="ranker", no_weights_py=False, population="legacy", ship=None, default=None)
    assert W.COMBINER[W.DEFAULT]["extends"] != "ranker"
    FIT.check_default(argparse.Namespace(**base))  # the shipped default (a set of several checkpoints) is not fitted on `ranker`: kept, no stop
    monkeypatch.setattr(W, "DEFAULT", "ranker-glacier-fragments-analogues")  # the default until 18 November 2026 extends `ranker`
    with pytest.raises(SystemExit, match="--default ranker or --default formula-only"):
        FIT.check_default(argparse.Namespace(**base))
    with pytest.raises(SystemExit, match="extends it"):
        FIT.check_default(argparse.Namespace(**{**base, "population": "evaluation", "ship": "unseen"}))
    for ok in ({"no_weights_py": True}, {"default": "ranker"}, {"population": "evaluation"}, {"fit": "fragments"}, {"fit": "formula-only"}):
        FIT.check_default(argparse.Namespace(**{**base, **ok}))
    monkeypatch.setattr(W, "DEFAULT", "formula-only")  # a default that does not extend the ranker set is kept
    FIT.check_default(argparse.Namespace(**base))


def test_the_shortlist_and_its_centring_weights():
    """shortlist.rows: each molecule's first n by the score with the library off, ties by the formula's rank, then the
    candidates' order; centring_weights: each molecule's softmax over its shortlisted rows."""
    from pipeline.isomer_rank import shortlist as SL
    mol = np.array([0, 0, 0, 0, 1, 1, 1])
    s = np.array([1.0, 3.0, 2.0, 3.0, 0.5, 0.1, 0.9])
    fr = np.array([1, 2, 1, 1, 1, 1, 1])
    short = SL.rows(mol, s, fr, 2)
    assert short.tolist() == [1, 3, 4, 6]  # molecule 0: rows 3 and 1 tie at 3.0 (row 3's formula ranks first); molecule 1: rows 6 and 4
    w = SL.centring_weights(mol, short, s)
    assert np.allclose(w[:2], 0.5) and np.allclose(w[2:], np.exp([0.5, 0.9]) / np.exp([0.5, 0.9]).sum())
    assert np.array_equal(w[2:], SL.probabilities(s[[4, 6]]))
    assert len(SL.centring_weights(mol, np.zeros(0, np.int64), s)) == 0
    assert np.array_equal(SL.centring_weights(mol, short, s, SL.EQUAL), np.ones(4))  # the equal centring reads no score
    assert np.array_equal(SL.centring_weights(mol, short, s, SL.PROBABILITY), w)
    with pytest.raises(ValueError, match="not one of"):
        SL.centring_weights(mol, short, s, "uniform")


# ----------------------------------------------------------------------------------- the centring (14 November 2026)

def test_the_equal_centring_by_hand():
    """frag, loss and ana against the plain mean over the shortlisted candidates of the formula (the equal centring) and
    against the mean weighted by the ranker's probabilities (the probability centring), on two formulas of two
    candidates each: inside a formula the two centrings differ by one constant per term, so no order inside it changes;
    between the formulas the constants differ, as the arithmetic of each mean says."""
    from clean.adducts import PROTON as H_PLUS
    from pipeline.isomer_rank import analogue as A
    from pipeline.isomer_rank import analogue_term as AT
    from pipeline.isomer_rank import fragment_term as FT
    from pipeline.isomer_rank import fragments as F
    from pipeline.isomer_rank import shortlist as SL
    smiles = ["CCOC(=O)CC", "CCCCC(=O)O", "NCCCCO", "CNCCCO"]  # C5H10O2 twice, C4H11NO twice
    fk = np.array([1, 1, 2, 2])
    score1 = np.array([0.0, 2.0, 1.0, -1.0])
    structs = F.structures(smiles)
    prec = float(R.mass_of(R.parse_formula("C5H10O2")[None, :])[0]) + H_PLUS
    peaks = np.unique(np.round(np.concatenate([s.frag for s in structs]), 6)) + H_PLUS  # every candidate's fragments: each pair differs on some
    peaks = peaks[peaks < prec - 1.5]
    nh3 = 17.026549
    spectra = FT.prepared([(np.r_[peaks, prec - nh3], np.r_[np.linspace(1.0, 0.2, len(peaks)), 0.5], prec, "[M+H]+")])
    sp = spectra[0][0]
    E = F.explain(structs, sp)
    can = F.can_lose(structs).astype(np.float64)
    strength = F.loss_strengths(sp)
    pi = SL.probabilities(score1)
    got = {c: FT.molecule_terms(SL.centring_weights(np.zeros(4, int), np.arange(4), score1, c), fk, structs, spectra) for c in SL.CENTRINGS}
    for v in (np.array([0, 1]), np.array([2, 3])):
        for c, wv in ((SL.EQUAL, np.full(2, 0.5)), (SL.PROBABILITY, pi[v] / pi[v].sum())):
            frag, loss = got[c]
            assert np.allclose(frag[v], (np.log(FT.EPS + E[v]) - np.log(FT.EPS + wv @ E[v])) @ sp.w)
            assert np.allclose(loss[v], (can[v] - wv @ can[v]) @ strength)
        for k in (0, 1):  # inside a formula: one constant, the same order
            d = got[SL.EQUAL][k][v] - got[SL.PROBABILITY][k][v]
            assert np.isclose(d[0], d[1])
            assert np.argsort(got[SL.EQUAL][k][v]).tolist() == np.argsort(got[SL.PROBABILITY][k][v]).tolist()
    shift = got[SL.EQUAL][0] - got[SL.PROBABILITY][0]
    assert not np.isclose(shift[0], shift[2])  # between the formulas the constants differ: the order between them can change
    # ana: the same arithmetic on K
    keys = np.array([T.competition_key(x) for x in smiles], object)
    fps = [A.fingerprint(x) for x in smiles]
    rel = ["CCCCCC(=O)O", "NCCCCCO"]
    an = A.Analogues(np.array([T.competition_key(x) for x in rel], object), np.arange(2), np.arange(2), np.array([0.9, 0.7]), np.array([0.8, 0.5]),
                     np.array([0.9, 0.7]), np.array([6, 5]), np.array([14.0, 14.0]), np.array([False, False]))
    afp = np.stack([A.fingerprint(x) for x in rel])
    K = (A.tanimoto(np.stack(fps), afp) * an.sim[None, :] ** AT.POWER).max(1)
    ana = {c: AT.molecule_terms(SL.centring_weights(np.zeros(4, int), np.arange(4), score1, c), fk, keys, fps, an, afp) for c in SL.CENTRINGS}
    for v in (np.array([0, 1]), np.array([2, 3])):
        assert np.allclose(ana[SL.EQUAL][v], np.log(AT.EPS + K[v]) - np.log(AT.EPS + K[v].mean()))
        assert np.allclose(ana[SL.PROBABILITY][v], np.log(AT.EPS + K[v]) - np.log(AT.EPS + (pi[v] / pi[v].sum()) @ K[v]))
        d = ana[SL.EQUAL][v] - ana[SL.PROBABILITY][v]
        assert np.isclose(d[0], d[1])
    d = ana[SL.EQUAL] - ana[SL.PROBABILITY]
    assert not np.isclose(d[0], d[2])


def test_a_set_runs_only_with_the_centring_it_was_fitted_with(tiny_chain, monkeypatch, tmp_path):
    """The centring is a property of a set of weights: the shipped fragment sets name the probability centring they were
    fitted and scored with, a set without a centred scorer has none, a weights file carries its own (a column; a file
    without one is of the probability centring, every fit's before the centring was named). Asking for another centring
    than the set's is refused, by the combiner and by the stage before it reads anything; so is a centring for a set
    without a centred scorer, an unknown name, a file of two centrings and a shipped fragment set that names none. The
    record names the centring, and a record written before it was named reads as the probability centring."""
    import copy

    from pipeline.isomer_rank import combiner as CB
    from pipeline.isomer_rank import shortlist as SL
    ids = ["m1"]
    centrings = {"ranker-fragments": SL.PROBABILITY, "ranker-fragments-analogues": SL.PROBABILITY, "ranker-glacier-fragments-analogues": SL.EQUAL,
                 "ranker-glacier-fragments-analogues-nplike": SL.EQUAL, "ranker-glacier-fragments-analogues-npshare": SL.EQUAL,
                 "ranker-glacier-fragments-analogues-npshare-before": SL.EQUAL, "ranker-glacier-fragments-analogues-npflag": SL.EQUAL,
                 "ranker-mean-of-three-glacier-fragments-analogues": SL.EQUAL,  # it holds the default set's weights on three checkpoints
                 "ranker-glacier-fragments-analogues-substructure": SL.EQUAL,
                 "ranker-mean-of-three-glacier-fragments-substructure-npshare-before": SL.EQUAL,  # the four changes together (combined.md)
                 "ranker-glacier-fragments-analogues-embedding": SL.EQUAL,
                 "ranker-mean-of-three-glacier-fragments-substructure-npflag-embedding": SL.EQUAL,  # round 2 of combined.md: the annotated side
                 "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-embedding": SL.EQUAL,  # and both sides with the embedding term
                 "ranker-glacier-fragments-analogues-batch": SL.EQUAL,
                 "ranker-mean-of-three-glacier-fragments-substructure-npflag": SL.EQUAL,  # the round-1 set's sibling without the NP share (combined.md)
                 "ranker-glacier-fragments-analogues-npflag-obtainable": SL.EQUAL,
                 "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable": SL.EQUAL,  # the pair with npobt (combined.md, round 5)
                 "ranker-mean-of-three-glacier-fragments-substructure-npflag-obtainable": SL.EQUAL,
                 # the default set with the fragment term's water rule on (the board check of 20 November 2026)
                 "ranker-mean-of-three-glacier-fragments-water-substructure-npshare-before-obtainable": SL.EQUAL,
                 # the default set with final30B in the place of final30 (the board check of 20 November 2026), and that with the water rule
                 "ranker-mean-of-three-final30b-glacier-fragments-substructure-npshare-before-obtainable": SL.EQUAL,
                 "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable": SL.EQUAL,
                 # the default set with sim67_timstof in place of sim50 (Track 2 timsTOF downstream evaluation, 24 November 2026)
                 "ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable": SL.EQUAL,
                 # Wave 2 Clean Two-Stage Zero-Identity Linear ListNet (v2_A_clean + sim67 + final30B, 26 November 2026)
                 "wave2_listnet_v2clean": SL.EQUAL,
                 # Wave C1/D 4-checkpoint ranker ensemble ens4_AB_ema (formate_equal, 28 November 2026)
                 "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable": SL.EQUAL,
                 # Track B v3.1 6-checkpoint ranker ensemble r6_v31 (formate_equal, zscore_mean, 1 December 2026)
                 "ranker-mean-of-six-r6-v31-glacier-fragments-water-substructure-npshare-before-obtainable": SL.EQUAL}
    for name in CB.names():
        cfg = CB.configure(name, ids, 1 / 3, **QUIET)
        assert cfg.centring == centrings.get(name)
        assert cfg.describe()["centring"] == cfg.centring
    assert CB.configure("ranker-fragments-analogues", ids, 1 / 3, centring=SL.PROBABILITY, **QUIET).centring == SL.PROBABILITY
    with pytest.raises(ValueError, match="fitted with the equal centring and runs only with it"):  # section 7a's refit, a named set
        CB.configure("ranker-glacier-fragments-analogues", ids, 1 / 3, centring=SL.PROBABILITY, **QUIET)
    for name in ("ranker-fragments", "ranker-fragments-analogues"):
        with pytest.raises(ValueError, match="fitted with the probability centring and runs only with it"):
            CB.configure(name, ids, 1 / 3, centring=SL.EQUAL, **QUIET)
    with pytest.raises(ValueError, match="a centring does not apply"):
        CB.configure("ranker-glacier", ids, 1 / 3, centring=SL.EQUAL, **QUIET)
    with pytest.raises(ValueError, match="not one of"):
        CB.configure("ranker-fragments", ids, 1 / 3, centring="uniform", **QUIET)
    base = pd.DataFrame({"molecule_id": ["m1", "m2", "m3", "m4", "m5"], "a": 1.0, "lambda": 0.1, "b": 2.0, "q": 1 / 3, "f": 1.0, "l": 0.5, "an": 2.0})
    files = {}
    for tag, extra in (("none", {}), ("equal", {"centring": SL.EQUAL}), ("probability", {"centring": SL.PROBABILITY}),
                       ("two", {"centring": [SL.EQUAL] * 4 + [SL.PROBABILITY]}), ("bad", {"centring": "uniform"})):
        files[tag] = tmp_path / f"w_{tag}.parquet"
        base.assign(**extra).to_parquet(files[tag], index=False)
    ids5 = base.molecule_id.tolist()
    none = CB.configure(files["none"], ids5, 1 / 3, **QUIET)
    assert none.centring == SL.PROBABILITY and "before 14 November 2026" in none.info["centring_rule"]
    assert CB.configure(files["equal"], ids5, 1 / 3, **QUIET).centring == SL.EQUAL
    assert CB.configure(files["probability"], ids5, 1 / 3, **QUIET).centring == SL.PROBABILITY
    with pytest.raises(ValueError, match="fitted with the equal centring"):
        CB.configure(files["equal"], ids5, 1 / 3, centring=SL.PROBABILITY, **QUIET)
    with pytest.raises(ValueError, match="fitted with the probability centring"):
        CB.configure(files["none"], ids5, 1 / 3, centring=SL.EQUAL, **QUIET)
    with pytest.raises(ValueError, match="one centring for every molecule"):
        CB.configure(files["two"], ids5, 1 / 3, **QUIET)
    with pytest.raises(ValueError, match="not one of"):
        CB.configure(files["bad"], ids5, 1 / 3, **QUIET)
    no_terms = tmp_path / "w_ranker.parquet"
    base.drop(columns=["f", "l", "an"]).assign(centring=SL.EQUAL).to_parquet(no_terms, index=False)
    assert CB.configure(no_terms, ids5, 1 / 3, **QUIET).centring is None  # no centred scorer: no centring, whatever the file says
    # the stage refuses the mismatch before it reads a candidate or needs a checkpoint
    d, spectra, _ = tiny_chain
    with pytest.raises(ValueError, match="runs only with it"):
        IR.run(d / "run" / "formula_to_isomer", spectra, tmp_path / "out", None, weights=files["equal"], centring=SL.PROBABILITY, **QUIET)
    with pytest.raises(ValueError, match="runs only with it"):
        IR.run(d / "run" / "formula_to_isomer", spectra, tmp_path / "out", None, weights="ranker-fragments-analogues", centring=SL.EQUAL, **QUIET)
    other = copy.deepcopy(W.COMBINER)
    del other["ranker-fragments"]["centring"]
    monkeypatch.setattr(W, "COMBINER", other)
    with pytest.raises(ValueError, match="names no centring"):
        CB.configure("ranker-fragments", ids, 1 / 3, **QUIET)
    monkeypatch.undo()
    # the record
    assert CB.recorded_centring({"config": {"configuration": {"scorers": ["formula", "cosine", "frag", "loss"], "centring": SL.EQUAL}}}) == SL.EQUAL
    assert CB.recorded_centring({"config": {"configuration": {"scorers": ["formula", "cosine", "frag", "loss"]}}}) == SL.PROBABILITY
    assert CB.recorded_centring({"config": {"tier": 3}}) == SL.PROBABILITY and CB.recorded_centring({"config": {"tier": 1}}) is None
    assert CB.recorded_centring({"config": {"configuration": {"scorers": ["formula", "cosine", "glacier"]}}}) is None


@pytest.mark.slow
@needs_checkpoint
def test_the_stage_centres_by_the_set_s_centring(tiny_chain, tiny_reference, ranker, tmp_path):
    """A weights file of the probability centring, and one that names none, write the same output bit for bit; one of
    the equal centring writes the fragment terms centred by equal weights over the same shortlist (fragment_term.terms
    with ones), differing from the probability centring's by one constant per molecule and formula; the record names
    the centring."""
    from pipeline.isomer_rank import fragment_term as FT
    from pipeline.isomer_rank import shortlist as SL
    d, spectra, _ = tiny_chain
    cand = d / "run" / "formula_to_isomer"
    w = pd.read_parquet(ranker_weights(tmp_path)).assign(f=3.0, l=0.5)
    out = {}
    for tag in ("none", SL.PROBABILITY, SL.EQUAL):
        path = tmp_path / f"w_{tag}.parquet"
        (w if tag == "none" else w.assign(centring=tag)).to_parquet(path, index=False)
        rec = IR.run(cand, spectra, tmp_path / tag, tiny_reference[0], weights=path, ranker=ranker, processes=1, **QUIET)
        assert rec["config"]["configuration"]["centring"] == (SL.PROBABILITY if tag == "none" else tag) == rec["config"]["fragment"]["centring"]
        out[tag] = pd.read_parquet(tmp_path / tag / "ranked.parquet")
    pd.testing.assert_frame_equal(out["none"], out[SL.PROBABILITY])
    t1 = IR.run(cand, spectra, tmp_path / "t1", None, weights=ranker_weights(tmp_path), ranker=ranker, processes=1, **QUIET)
    assert t1["config"]["configuration"]["centring"] is None
    r1 = pd.read_parquet(tmp_path / "t1" / "ranked.parquet")
    m = r1.molecule_id.map({k: i for i, k in enumerate(sorted(r1.molecule_id.unique()))}).to_numpy()
    o = np.lexsort((r1["rank"].to_numpy(), m))
    sm = r1.smiles.to_numpy()[o]
    spec = IR.read_spectra(spectra, sorted(r1.molecule_id.unique()), ranker_columns=True)

    def spectra_of(i):
        return [(spec["mz"][spec["off"][j]:spec["off"][j + 1]], spec["it"][spec["off"][j]:spec["off"][j + 1]], spec["precursor"][j], spec["adduct"][j])
                for j in np.flatnonzero(spec["mol"] == i)]
    short = SL.rows(m[o], r1.score.to_numpy()[o], r1.formula_rank.to_numpy()[o], FT.SCOPE)
    frag, loss, _ = FT.terms(m[o], short, np.ones(len(short)), r1.formula_key.to_numpy()[o], lambda rows: sm[rows], spectra_of, **QUIET)
    by_key = dict(zip(zip(r1.molecule_id.to_numpy()[o], r1.key.to_numpy()[o]), 3.0 * frag + 0.5 * loss))
    e = out[SL.EQUAL]
    assert np.allclose(e.fragment, [by_key[k] for k in zip(e.molecule_id, e.key)])
    j = e.merge(out[SL.PROBABILITY], on=["molecule_id", "key"], suffixes=("_e", "_p"))
    assert len(j) == len(e)
    spread = (j.fragment_e - j.fragment_p).groupby([j.molecule_id, j.formula_key_e]).agg(lambda x: x.max() - x.min())
    assert (spread < 1e-9).all()


# ------------------------------------------------------------------------- the pooling of the ranker's cosine (the cap)

def test_the_capped_pooling_by_hand():
    """contrastive.weighted_mean with the cap divides by the larger of the weight sum and 1: one weight-1 spectrum is
    unchanged, one spectrum of weight 0.2 keeps a fifth of its cosine, weights that sum to more than 1 are unchanged, two
    weak spectra of 0.2 keep two fifths of their mean; without the cap the arithmetic is the weighted mean, bit for bit."""
    from pipeline.isomer_rank.contrastive import weighted_mean
    from pipeline.isomer_rank import scorers as SR
    sims = np.array([[0.5, -0.2, 0.9], [0.1, 0.3, 0.7]], np.float32)  # (spectra, rows)
    one = np.array([1.0], np.float32)
    assert np.array_equal(weighted_mean(sims[:1], one, capped=True), weighted_mean(sims[:1], one)) and np.allclose(weighted_mean(sims[:1], one), sims[0])
    weak = np.array([0.2], np.float32)
    assert np.allclose(weighted_mean(sims[:1], weak, capped=True), 0.2 * sims[0], atol=1e-7) and np.allclose(weighted_mean(sims[:1], weak), sims[0])
    for w in ([0.4, 0.8], [1.0, 0.2], [0.5, 0.5]):  # the weights sum to 1 or more: unchanged
        w = np.array(w, np.float32)
        assert np.array_equal(weighted_mean(sims, w, capped=True), weighted_mean(sims, w))
    two = np.array([0.2, 0.2], np.float32)
    assert np.allclose(weighted_mean(sims, two, capped=True), 0.4 * sims.mean(0), atol=1e-7)
    acc = np.zeros(3, np.float32)
    for j in range(2):
        acc += np.float32(0.4) * sims[j] if j == 0 else np.float32(0.3) * sims[j]
    w = np.array([0.4, 0.3], np.float32)
    assert np.array_equal(weighted_mean(sims, w), (acc / w.sum(dtype=np.float32)).astype(np.float32).astype(np.float64))
    assert SR.check_pooling(SR.CAPPED) == "capped" and SR.POOLING_BEFORE == SR.WEIGHTED_MEAN == "weighted-mean"
    with pytest.raises(ValueError, match="not one of"):
        SR.check_pooling("max")


def test_the_pooling_is_a_property_of_the_sets(monkeypatch, tmp_path):
    """The `ranker` set names the weighted mean, every set that extends it names it as fitted on, and a set fitted on
    another pooling is refused as stale; formula-only has no pooling. A dev run may ask for the cap with every weight
    held (the record says it asked), not for a set without the ranker's cosine; a weights file carries its pooling (one
    value). A record written before the pooling was named reads as the weighted mean when it had the cosine."""
    import copy

    from pipeline.isomer_rank import combiner as CB
    ids = ["m1"]
    for name in CB.names():
        cfg = CB.configure(name, ids, 1 / 3, **QUIET)
        want = None if name == "formula-only" else "weighted-mean"
        assert cfg.describe()["pooling"] == want and (want is None or cfg.ranker["pooling"] == want)
        if "extends" in W.COMBINER[name]:
            assert W.COMBINER[name]["fitted_on"]["pooling"] == W.COMBINER["ranker"]["pooling"] == "weighted-mean"
    g = CB.configure("ranker-glacier", ids, 1 / 3, pooling="capped", **QUIET)
    shipped = CB.configure("ranker-glacier", ids, 1 / 3, **QUIET)
    assert g.ranker["pooling"] == "capped" and g.info["pooling_asked"]["set"] == "weighted-mean" and g.weights == shipped.weights and g.lam == shipped.lam
    assert CB.configure("ranker-glacier", ids, 1 / 3, pooling="weighted-mean", **QUIET).info.get("pooling_asked") is None
    with pytest.raises(ValueError, match="does not apply to a set without it"):
        CB.configure("formula-only", ids, 1 / 3, pooling="capped", **QUIET)
    with pytest.raises(ValueError, match="not one of"):
        CB.configure("ranker", ids, 1 / 3, pooling="max", **QUIET)
    base = pd.DataFrame({"molecule_id": ["m1", "m2"], "a": 1.0, "lambda": 0.1, "b": 2.0, "q": 1 / 3})
    for tag, extra in (("capped", {"pooling": "capped"}), ("none", {}), ("two", {"pooling": ["capped", "weighted-mean"]})):
        base.assign(**extra).to_parquet(tmp_path / f"{tag}.parquet", index=False)
    assert CB.configure(tmp_path / "capped.parquet", ["m1", "m2"], 1 / 3, **QUIET).ranker["pooling"] == "capped"
    assert CB.configure(tmp_path / "none.parquet", ["m1", "m2"], 1 / 3, **QUIET).ranker["pooling"] == "weighted-mean"
    with pytest.raises(ValueError, match="one pooling for every molecule"):
        CB.configure(tmp_path / "two.parquet", ["m1", "m2"], 1 / 3, **QUIET)
    other = copy.deepcopy(W.COMBINER)
    other["ranker"]["pooling"] = "capped"  # a ranker set of another pooling: the sets fitted on the weighted mean are stale
    monkeypatch.setattr(W, "COMBINER", other)
    with pytest.raises(ValueError, match="was fitted on other weights of 'ranker'"):
        CB.configure("ranker-glacier", ids, 1 / 3, **QUIET)
    monkeypatch.undo()
    assert CB.recorded_pooling({"config": {"configuration": {"pooling": "capped"}}}) == "capped"
    assert CB.recorded_pooling({"config": {"configuration": {"scorers": ["formula", "cosine"]}, "spectral": {"model": "x"}}}) == "weighted-mean"
    assert CB.recorded_pooling({"config": {"tier": 1}}) == "weighted-mean" and CB.recorded_pooling({"config": {"tier": 0, "spectral": None}}) is None


@pytest.mark.slow
@needs_checkpoint
def test_the_stage_caps_the_pooled_cosine(tiny_chain, tiny_reference, ranker, tmp_path, monkeypatch):
    """The cap in the stage, from the checkpoint and from a cosine cache alike: a molecule with an [M+H]+ spectrum is
    scored as before, bit for bit; a molecule whose only spectrum is [M+Na]+ gets a fifth of its cosine in the spectral
    column, and the shortlist and the score read that cosine; the record names the pooling and that the run asked."""
    from pipeline.isomer_rank import cosine_cache as CC
    d, spectra, _ = tiny_chain
    cand = unchained(d / "run" / "formula_to_isomer", tmp_path)
    t = pd.read_parquet(spectra)
    t["adduct"] = ["[M+Na]+" if m == "m2" else a for m, a in zip(t.molecule_id, t.adduct)]  # m2: one weak-adduct spectrum only
    t.to_parquet(tmp_path / "weak.parquet", index=False)
    w1 = ranker_weights(tmp_path)
    kw = dict(ranker=ranker, processes=1, **QUIET)
    plain = IR.run(cand, tmp_path / "weak.parquet", tmp_path / "plain", None, weights=w1, **kw)
    capped = IR.run(cand, tmp_path / "weak.parquet", tmp_path / "capped", None, weights=w1, pooling="capped", **kw)
    assert plain["config"]["configuration"]["pooling"] == "weighted-mean" and capped["config"]["configuration"]["pooling"] == "capped"
    assert capped["config"]["weights"]["pooling_asked"]["run"] == "capped" and capped["config"]["spectral"]["pooling"]["name"] == "capped"
    p, c = (pd.read_parquet(tmp_path / n / "ranked.parquet") for n in ("plain", "capped"))
    pd.testing.assert_frame_equal(p[p.molecule_id != "m2"], c[c.molecule_id != "m2"])
    j = p[p.molecule_id == "m2"].merge(c[c.molecule_id == "m2"], on="key", suffixes=("_p", "_c"))
    assert len(j) and np.allclose(j.spectral_c, 0.2 * j.spectral_p, atol=1e-6) and np.allclose(j.score_c - j.spectral_c, j.score_p - j.spectral_p)
    CC.build(2, candidates=cand, spectra=tmp_path / "weak.parquet", out=tmp_path / "cache", ranker=CKPT, threads=2, processes=1, **QUIET)
    cached = IR.run(cand, tmp_path / "weak.parquet", tmp_path / "cached", None, weights=w1, cosines=tmp_path / "cache", pooling="capped", **kw)
    assert cached["config"]["configuration"]["pooling"] == "capped"
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "cached" / "ranked.parquet"), c)
    # the shortlist reads the capped cosine: the score it ranks by (captured) is, row for row, the prior, the formula term
    # and the capped spectral term of the run with the fragment terms
    from pipeline.isomer_rank import shortlist as SL
    seen, real = {}, SL.rows

    def rows(mol, score, formula_rank, n=SL.SIZE, **kw):
        seen["mol"], seen["score"] = np.asarray(mol).copy(), np.asarray(score, np.float64).copy()
        return real(mol, score, formula_rank, n, **kw)
    monkeypatch.setattr(SL, "rows", rows)
    wf = tmp_path / "wf.parquet"
    pd.read_parquet(w1).assign(f=1.0, l=0.5).to_parquet(wf, index=False)
    IR.run(cand, tmp_path / "weak.parquet", tmp_path / "short", None, weights=wf, pooling="capped", **kw)
    r = pd.read_parquet(tmp_path / "short" / "ranked.parquet")
    code = pd.read_parquet(cand / "molecules.parquet").molecule_id.tolist().index("m2")
    s1 = seen["score"][seen["mol"] == code]
    kept = (r.prior + r.formula + r.spectral)[r.molecule_id == "m2"].to_numpy()
    assert len(kept) and (r.spectral[r.molecule_id == "m2"].abs() > 1e-6).any()
    assert all(np.isclose(s1, x, rtol=0, atol=1e-9).any() for x in kept)


def test_the_shipped_fragment_sets_keep_their_numbers_and_the_probability_centring():
    """The two fragment sets scored on the public board keep the weights of their fit (the dated record
    fit_evidence_evaluation.json, `tiers` 2 and 3) and the probability centring they were fitted and scored with; the
    one shipped set that holds GLACIER's term with the fragment terms is ranker-glacier-fragments-analogues (section
    7a's refit, the user's decision of 15 November 2026), the default since the user's decisions of 16 to 17 November
    2026; the other sets that hold them (-nplike, -npshare, -npshare-before) are that set's block with
    natural-product-likeness's weights (test_structure_prior.py)."""
    from pipeline.isomer_rank import combiner as CB
    rec = json.loads((ROOT / "pipeline" / "results" / "isomer_rank" / "fit_evidence_evaluation.json").read_text())
    for name, tier in (("ranker-fragments", "2"), ("ranker-fragments-analogues", "3")):
        fit = rec["tiers"][tier]["all"]
        block = W.COMBINER[name]
        assert {n: block[n] for n in FIT.EVIDENCE_SETS[name]} == {n: fit[n] for n in FIT.EVIDENCE_SETS[name]}
        assert block["centring"] == "probability" and CB.configure(name, ["m1"], 1 / 3, **QUIET).centring == "probability"
    assert (W.COMBINER["ranker-fragments-analogues"]["f"], W.COMBINER["ranker-fragments-analogues"]["l"], W.COMBINER["ranker-fragments-analogues"]["an"]) == \
        (2.3578, 0.2871, 3.1566)
    assert W.DEFAULT == "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"  # the default since 21 November 2026; FIT.GLACIER_FRAGMENTS_SET until 18 November 2026
    # the sets with GLACIER's term and the fragment terms on one checkpoint: the refit, the natural-product sets
    # (structure_prior.md, annotated_subclass.md: the default's block and their own weights; test_structure_prior.py,
    # test_annotation_kind.py) and the candidate that changes only its analogue term's form (analogue_variants.md), each
    # written beside it by its own script
    structure = [f"{FIT.GLACIER_FRAGMENTS_SET}-{s}" for s in ("npflag", "npflag-obtainable", "nplike", "npshare", "npshare-before")]
    assert sorted(n for n in CB.names() if "c" in CB.resolve(n) and "f" in CB.resolve(n) and "ranker_files" not in CB.resolve(n)) == \
        sorted([FIT.GLACIER_FRAGMENTS_SET, *structure, FIT.GLACIER_FRAGMENTS_SET + "-substructure", FIT.GLACIER_FRAGMENTS_SET + "-embedding", FIT.GLACIER_FRAGMENTS_SET + "-batch"])
    for name in structure:
        assert {k: v for k, v in W.COMBINER[name].items() if not k.startswith("np") and k != "provenance"} == \
            {k: v for k, v in W.COMBINER[FIT.GLACIER_FRAGMENTS_SET].items() if k != "provenance"}
    assert "analogue_form" not in W.COMBINER[FIT.GLACIER_FRAGMENTS_SET] and "analogue_form" in W.COMBINER[FIT.GLACIER_FRAGMENTS_SET + "-substructure"]


def test_the_evidence_fit_reads_one_centring_and_cannot_tell_the_two_apart(tmp_path):
    """fit.evidence_table refuses term tables of another centring than the fit's (a table without the column is of the
    probability centring); a fit under the equal centring writes no weights.py; and inside a comparison set (one formula,
    one class) a constant added to each term per molecule and formula, which is all a change of centring does there,
    leaves the fitted weights as they were."""
    import argparse
    run = tmp_path / "ranked" / "d" / FIT.RANKER_RUN
    run.mkdir(parents=True)
    plain = {"config": {"weights_set": "ranker", "keep": 100, "simulated": None, "configuration": {"scorers": ["formula", "cosine"]},
                        "weights": {"per_molecule": False, **{k: W.COMBINER["ranker"][k] for k in ("a", "lambda", "b")}}},
             "input": {"reference": None, "ranker": {"sha256": W.COMBINER["ranker"]["ranker_sha256"]}}}
    (run / "record.json").write_text(json.dumps(plain))
    pd.DataFrame({"molecule_id": ["m1", "m1"], "rank": [1, 2], "key": ["K1", "K2"], "formula_key": np.array([7, 7], np.uint64),
                  "score": [1.0, 0.5]}).to_parquet(run / "ranked.parquet", index=False)
    for sub, cols in (("frag", {"frag": [0.1, -0.1], "loss": [0.0, 0.0]}), ("ana", {"ana": [0.2, -0.2]})):
        (tmp_path / sub).mkdir()
        pd.DataFrame({"molecule_id": ["m1", "m1"], "key": ["K1", "K2"], **cols, "centring": "equal"}).to_parquet(tmp_path / sub / "d.parquet", index=False)
    with pytest.raises(ValueError, match="holds terms of the equal centring; this fit is of the probability centring"):
        FIT.evidence_table(None, tmp_path / "ranked", tmp_path / "frag", tmp_path / "ana", datasets=["d"])
    for sub in ("frag", "ana"):  # a table written before the centring was named: the probability centring
        pd.read_parquet(tmp_path / sub / "d.parquet").drop(columns="centring").to_parquet(tmp_path / sub / "d.parquet", index=False)
    with pytest.raises(ValueError, match="holds terms of the probability centring; this fit is of the equal centring"):
        FIT.evidence_table(None, tmp_path / "ranked", tmp_path / "frag", tmp_path / "ana", datasets=["d"], centring="equal")
    base = dict(fit="fragments", no_weights_py=False, population="legacy", ship=None, default=None)
    with pytest.raises(SystemExit, match="pass --no-weights-py"):
        FIT.check_default(argparse.Namespace(**base, centring="equal"))
    FIT.check_default(argparse.Namespace(**{**base, "no_weights_py": True}, centring="equal"))
    FIT.check_default(argparse.Namespace(**base, centring="probability"))
    # the fit inside comparison sets: a constant per molecule and formula moves no weight
    rng = np.random.default_rng(1)
    frames = []
    for i in range(400):
        n = 10
        fk = np.uint64(2**60) + rng.integers(0, 2, n).astype(np.uint64)
        g = pd.DataFrame({"dataset": "d", "molecule_id": f"m{i:04d}", "rank": np.arange(1, n + 1), "key": [f"k{j}" for j in range(n)], "formula_key": fk,
                          "annotated": True, "score": rng.normal(0, 1, n), "frag": rng.normal(0, 1, n), "loss": rng.normal(0, 1, n), "ana": rng.normal(0, 1, n)})
        z = g.score + 2.0 * g.frag + 0.5 * g.loss + 1.5 * g.ana
        same = (g.formula_key == g.formula_key[0]).to_numpy()
        pr = np.where(same, np.exp(z - z[same].max()), 0.0)
        g["is_answer"] = np.arange(n) == rng.choice(n, p=pr / pr.sum())
        frames.append(g)
    s = FIT.comparison_sets(pd.concat(frames, ignore_index=True))
    shift = {t: pd.Series(rng.normal(0, 3, 2 * 400)) for t in ("frag", "loss", "ana")}
    code = (s.molecule_id.str[1:].astype(int) * 2 + (s.formula_key.astype("int64") & 1)).to_numpy()
    moved = s.assign(**{t: s[t] + shift[t].to_numpy()[code] for t in shift})
    names = FIT.EVIDENCE_SETS["ranker-fragments-analogues"]
    one, two = FIT.fit_evidence(s, names), FIT.fit_evidence(moved, names)
    assert all(abs(one[k] - two[k]) < 1e-3 for k in names) and abs(one["mean_log_probability_of_the_answer_within_its_set"]
                                                                   - two["mean_log_probability_of_the_answer_within_its_set"]) < 1e-4


# ------------------------------------------- GLACIER's term and the fragment terms together (the rule of 14 November 2026)

REUSE = "ranker-glacier+ranker-fragments-analogues"  # pipeline/docs/ranking-stage-decoupled.md, section 7a: the candidate "reuse"


def test_shipped_sets_combine_by_name_and_no_number_is_written(monkeypatch):
    """`ranker-glacier+ranker-fragments-analogues`: the ranker's a, lambda and b, ranker-glacier's c and GLACIER's
    setting, ranker-fragments-analogues' f, l, an, constants and centring, each read from the set that holds it; the
    shortlist of 100; the provenance of both. Refused: two sets that weigh the same scorer, a set named twice, a set
    that does not extend the ranker's, an unknown set, a stale part, parts that name a constant differently, and
    another centring than the analogue set's. weights.COMBINER holds no such set and the default is not it."""
    import copy

    from pipeline.isomer_rank import combiner as CB
    cfg = CB.configure(REUSE, ["m1"], 1 / 3, **QUIET)
    R_, G_, A_ = W.COMBINER["ranker"], W.COMBINER["ranker-glacier"], W.COMBINER["ranker-fragments-analogues"]
    assert cfg.scorers == ("formula", "cosine", "glacier", "frag", "loss", "ana") and cfg.shortlist == 100 and not cfg.shortlisted_first
    assert (cfg.weights["formula"], cfg.lam, cfg.weights["cosine"]) == (R_["a"], R_["lambda"], R_["b"]) and cfg.weights["glacier"] == G_["c"]
    assert (cfg.weights["frag"], cfg.weights["loss"], cfg.weights["ana"]) == (A_["f"], A_["l"], A_["an"]) and cfg.centring == A_["centring"] == "probability"
    assert cfg.glacier == {k: G_[k] for k in ("glacier_sha256", "adduct", "energy_ev", "instrument")}
    assert cfg.eps == {"frag": A_["eps"], "ana": A_["analogue_eps"]} and set(cfg.info["provenance"]) == {"ranker-glacier", "ranker-fragments-analogues"}
    assert cfg.info["combined_from"] == ["ranker-glacier", "ranker-fragments-analogues"] and REUSE not in W.COMBINER and W.DEFAULT != REUSE
    assert CB.configure("ranker-fragments-analogues+ranker-glacier", ["m1"], 1 / 3, **QUIET).weights == cfg.weights  # the order of the parts does not matter
    for bad, why in (("ranker-fragments+ranker-fragments-analogues", "both weigh"), ("ranker-glacier+ranker-glacier", "two or more different"),
                     ("formula-only+ranker-glacier", "only sets that extend"), ("ranker+ranker-glacier", "only sets that extend"),
                     ("ranker-glacier+no-such-set", "no set of weights named"), ("ranker-glacier+", "two or more different")):
        with pytest.raises(ValueError, match=why):
            CB.configure(bad, ["m1"], 1 / 3, **QUIET)
    with pytest.raises(ValueError, match="fitted with the probability centring"):
        CB.configure(REUSE, ["m1"], 1 / 3, centring="equal", **QUIET)
    other = copy.deepcopy(W.COMBINER)
    other["ranker-fragments-analogues"]["fitted_on"]["b"] = R_["b"] + 1.0
    monkeypatch.setattr(W, "COMBINER", other)
    with pytest.raises(ValueError, match="was fitted on other weights of 'ranker'"):
        CB.configure(REUSE, ["m1"], 1 / 3, **QUIET)
    monkeypatch.undo()
    other = copy.deepcopy(W.COMBINER)
    other["ranker-glacier"]["shortlist"] = 50
    monkeypatch.setattr(W, "COMBINER", other)
    with pytest.raises(ValueError, match="name 'shortlist' differently"):
        CB.configure(REUSE, ["m1"], 1 / 3, **QUIET)


@pytest.mark.slow
@needs_checkpoint
def test_the_stage_computes_glacier_s_term_and_the_fragment_terms_together(tiny_chain, tiny_reference, ranker, tmp_path):
    """One run with GLACIER's term and the fragment, loss and analogue terms: its simulated column is the run of
    GLACIER's term alone, its fragment and analogue columns the run of those terms alone, and its score the prior plus
    every column; the two shipped sets combined by name, and the named set ranker-glacier-fragments-analogues, each
    write what a weights file of the same numbers writes."""
    from pipeline.isomer_rank import analogue as A
    from pipeline.isomer_rank import combiner as CB
    d, spectra, _ = tiny_chain
    cand = d / "run" / "formula_to_isomer"
    ref_dir = tiny_reference[0]
    structures = tmp_path / "structures.parquet"
    A.build_structures(ref_dir.parent / "table.parquet", ref_dir, structures, processes=1, log=lambda *a: None)
    rng = np.random.default_rng(3)
    smiles = sorted(set(pd.read_parquet(cand / "candidates.parquet").smiles))
    store = write_store(tmp_path / "store", {s: (np.sort(rng.uniform(20, 60, 5)), rng.uniform(0.1, 1, 5)) for s in smiles})
    whole = CB.resolve(REUSE)
    ids = ["m1", "m2", "m3", "m4", "m5"]
    base = pd.DataFrame({"molecule_id": ids, "a": whole["a"], "lambda": whole["lambda"], "b": whole["b"], "q": whole["q"]})
    files = {}
    for tag, cols in (("glacier", {"c": whole["c"]}), ("fragments", {"f": whole["f"], "l": whole["l"], "an": whole["an"], "centring": whole["centring"]}),
                      ("both", {"c": whole["c"], "f": whole["f"], "l": whole["l"], "an": whole["an"], "centring": whole["centring"]})):
        files[tag] = tmp_path / f"w_{tag}.parquet"
        base.assign(**cols).to_parquet(files[tag], index=False)
    kw = dict(ranker=ranker, processes=1, simulations=[store], simulation_cache=False, analogue_reference=ref_dir, structures=structures, **QUIET)
    out = {}
    for tag, weights in (*files.items(), ("named", REUSE)):
        rec = IR.run(cand, spectra, tmp_path / tag, ref_dir, weights=weights, **kw)
        out[tag] = pd.read_parquet(tmp_path / tag / "ranked.parquet")
        if tag in ("both", "named"):
            assert rec["config"]["configuration"]["scorers"] == ["formula", "cosine", "glacier", "frag", "loss", "ana"]
            assert rec["config"]["configuration"]["centring"] == "probability" and rec["config"]["simulated"] is not None
    b = out["both"]
    assert b.simulated.notna().any() and b.fragment.notna().all() and b.analogue.notna().all()
    assert np.allclose(b.score, b.prior + b.formula + b.spectral + b.simulated.fillna(0.0) + b.fragment + b.analogue)
    for tag, cols in (("glacier", ["simulated"]), ("fragments", ["fragment", "analogue"])):
        j = b.merge(out[tag], on=["molecule_id", "key"], suffixes=("", "_alone"))
        assert len(j) == len(b)
        for c in cols:
            assert np.allclose(j[c].to_numpy(np.float64), j[f"{c}_alone"].to_numpy(np.float64), equal_nan=True), c
    pd.testing.assert_frame_equal(out["named"], b)
    # "refit" as a named set (15 November 2026) writes what a weights file of its numbers and its equal centring writes
    refit = CB.resolve(FIT.GLACIER_FRAGMENTS_SET)
    files["refit"] = tmp_path / "w_refit.parquet"
    base.assign(**{k: refit[k] for k in ("c", "f", "l", "an", "centring")}).to_parquet(files["refit"], index=False)
    for tag, weights in (("refit_file", files["refit"]), ("refit_named", FIT.GLACIER_FRAGMENTS_SET)):
        rec = IR.run(cand, spectra, tmp_path / tag, ref_dir, weights=weights, **kw)
        out[tag] = pd.read_parquet(tmp_path / tag / "ranked.parquet")
        assert rec["config"]["configuration"]["centring"] == "equal" and rec["config"]["simulated"] is not None
    pd.testing.assert_frame_equal(out["refit_named"], out["refit_file"])


def test_the_fit_around_glacier_s_term_reads_ranker_glacier_s_runs(tmp_path):
    """fit.with_glacier: GLACIER's term of a run of the shipped ranker-glacier set (its `simulated` column on the
    shortlisted rows) joins the ranker's scope rows, and the offset is the ranker's score plus it (0 for a molecule
    without a comparable spectrum); refused when the two runs' shortlists differ. fit.check_glacier_run refuses a run
    that is not ranker-glacier's with the library off: another c, the library on, a weights file, the fragment terms."""
    from pipeline.isomer_rank import combiner as CB
    R_, G_ = CB.resolve("ranker"), CB.resolve("ranker-glacier")
    rec = {"config": {"weights_set": "ranker-glacier", "keep": 100, "configuration": {"scorers": ["formula", "cosine", "glacier"]},
                      "weights": {"per_molecule": False, **{k: R_[k] for k in ("a", "lambda", "b")}},
                      "simulated": {"c": G_["c"], "top": 100, **{k: G_[k] for k in ("glacier_sha256", "adduct", "energy_ev", "instrument")}}},
           "input": {"reference": None, "ranker": {"sha256": R_["ranker_sha256"]}}}
    run = tmp_path / "glacier"
    run.mkdir()
    (run / "record.json").write_text(json.dumps(rec))
    g = pd.DataFrame({"molecule_id": ["m1", "m1", "m1", "m2", "m2"], "rank": [1, 2, 3, 1, 2], "key": ["K2", "K1", "K3", "J1", "J2"],
                      "simulated": [3.0, 1.0, None, None, None]})
    g.to_parquet(run / "ranked.parquet", index=False)
    r = pd.DataFrame({"molecule_id": ["m1", "m1", "m2", "m2"], "rank": [1, 2, 1, 2], "key": ["K1", "K2", "J1", "J2"], "score": [2.0, 1.5, 0.3, 0.1]})
    got = FIT.with_glacier(r, run)
    assert got.glacier.tolist() == [1.0, 3.0, 0.0, 0.0] and np.allclose(got.score, [3.0, 4.5, 0.3, 0.1])
    (run / "record.json").write_text(json.dumps({**rec, "config": {**rec["config"], "configuration": {**rec["config"]["configuration"], "pooling": "capped"}}}))
    with pytest.raises(ValueError, match="pools the ranker's cosine as 'capped'"):  # the ranker's runs pool as scored
        FIT.with_glacier(r, run, "weighted-mean")
    assert FIT.with_glacier(r, run, "capped").glacier.tolist() == [1.0, 3.0, 0.0, 0.0]
    (run / "record.json").write_text(json.dumps(rec))
    g.assign(simulated=[3.0, 1.0, 0.5, None, None]).to_parquet(run / "ranked.parquet", index=False)  # a third shortlisted row: other shortlists
    with pytest.raises(ValueError, match="does not cover the same shortlist"):
        FIT.with_glacier(r, run)
    import copy
    for change in ({"config": {"simulated": {"c": 5.0}}}, {"input": {"reference": {"path": "x"}}}, {"config": {"weights": {"per_molecule": True}}},
                   {"config": {"configuration": {"scorers": ["formula", "cosine", "glacier", "frag", "loss"]}}}):
        bad = copy.deepcopy(rec)
        for part, values in change.items():
            for k, v in values.items():
                bad[part][k] = {**bad[part][k], **v} if isinstance(bad[part].get(k), dict) and isinstance(v, dict) else v
        with pytest.raises(ValueError):
            FIT.check_glacier_run(bad, run)
    FIT.check_glacier_run(rec, run)


def test_the_fit_around_glacier_s_term_fits_f_l_and_an_on_molecules_neither_model_saw(monkeypatch, tmp_path):
    """fit.py --fit fragments --glacier-runs on synthetic comparison sets: only the analogue set's f, l and an are
    fitted, on the natural-product molecules of folds 0 to 4 that neither the ranker nor GLACIER saw; the per-molecule
    weights carry GLACIER's c, the centring and the weights fitted without each fold; the record names GLACIER's term;
    and the fit writes no weights.py (refused without --no-weights-py), as one under another option than --glacier-runs
    keeps refusing a base run with GLACIER's term."""
    import argparse
    rng = np.random.default_rng(5)
    frames, answers = [], []
    datasets = ("enveda_natural_products", "public_natural_products", "gnps_timstof_stress", "timsbench_plant_standards")
    for i in range(600):
        ds = datasets[i % 4]
        n = 8
        m = f"m{i:04d}"
        g = pd.DataFrame({"dataset": ds, "molecule_id": m, "rank": np.arange(1, n + 1), "key": [f"k{j}" for j in range(n)],
                          "formula_key": np.uint64(2**60) + rng.integers(0, 2, n).astype(np.uint64), "annotated": True,
                          "score": rng.normal(0, 1, n), "glacier": rng.uniform(0, 3, n), "frag": rng.normal(0, 1, n), "loss": rng.normal(0, 1, n),
                          "ana": rng.normal(0, 1, n)})
        z = g.score + 2.0 * g.frag + 0.5 * g.loss + 1.5 * g.ana
        same = (g.formula_key == g.formula_key[0]).to_numpy()
        pr = np.where(same, np.exp(z - z[same].max()), 0.0)
        g["is_answer"] = np.arange(n) == rng.choice(n, p=pr / pr.sum())
        frames.append(g)
        answers.append({"dataset": ds, "molecule_id": m, "fold": i % 5, "trained_on": False, "glacier_seen": bool(i % 3 == 0)})
    d = pd.concat(frames, ignore_index=True)
    ans = pd.DataFrame(answers)

    class Fake:
        def __init__(self, *a, **k):
            self.answers = ans
            self.ranker_sha256 = W.COMBINER["ranker"]["ranker_sha256"]
    seen = {}

    def table(c, ranked, fragments, analogues, datasets=None, centring="probability", glacier=None):
        seen["glacier"], seen["centring"] = glacier, centring
        return d.copy()
    import pipeline.isomer_rank.fit as fit_module
    monkey = pytest.MonkeyPatch()
    monkey.setattr(fit_module, "EvaluationCandidates", Fake)
    monkey.setattr(fit_module, "evidence_table", table)
    monkey.setattr(fit_module, "runs_pooling", lambda *x: "weighted-mean")  # the pooling of the (synthetic) runs read
    try:
        a = argparse.Namespace(fit="fragments", runs="r", caches="c", evaluation=None, ranked="t", fragments="f", analogues="a", weights_out=str(tmp_path / "w"),
                               no_weights_py=True, default=None, centring="probability", record=None, datasets=None, glacier_runs=str(tmp_path / "tree"),
                               population="legacy", ship=None)
        monkey.setattr(fit_module, "RESULTS", tmp_path)
        FIT.check_default(a)
        FIT.main_evaluation_evidence(a)
        first = dict(seen)
        # a fit under the equal centring without --record writes its own record, never the shipped sets' fit_evidence_evaluation.json
        FIT.main_evaluation_evidence(argparse.Namespace(**{**vars(a), "glacier_runs": None, "centring": "equal", "weights_out": str(tmp_path / "w_equal")}))
        assert (tmp_path / "fit_evidence_equal_centring.json").exists() and not (tmp_path / "fit_evidence_evaluation.json").exists()
    finally:
        monkey.undo()
    assert first == {"glacier": str(tmp_path / "tree"), "centring": "probability"}
    rec = json.loads((tmp_path / "fit_evidence_with_glacier.json").read_text())
    assert set(rec["sets"]) == {"ranker-fragments-analogues"} and rec["glacier"]["c"] == W.COMBINER["ranker-glacier"]["c"]
    fitted = ans[ans.dataset.isin(FIT.EVIDENCE_FIT_DATASETS) & ~ans.glacier_seen]
    s = FIT.comparison_sets(d.merge(fitted[["dataset", "molecule_id"]], on=["dataset", "molecule_id"]))
    full = rec["sets"]["ranker-fragments-analogues"]["all"]
    assert full["sets"] == s.molecule_id.nunique() and abs(full["f"] - 2.0) < 0.5 and abs(full["an"] - 1.5) < 0.5
    w = pd.read_parquet(tmp_path / "w" / "joint_ana" / "public_natural_products.parquet")
    assert (w.c == W.COMBINER["ranker-glacier"]["c"]).all() and set(w.centring) == {"probability"} and set(w.pooling) == {"weighted-mean"}
    assert {"f", "l", "an"} <= set(w.columns)
    per_fold = rec["sets"]["ranker-fragments-analogues"]["folds_fit"]
    assert all(row.f == per_fold[str(row.fold)]["f"] for row in w.itertuples())
    with pytest.raises(SystemExit, match="pass --no-weights-py"):
        FIT.check_default(argparse.Namespace(**{**vars(a), "no_weights_py": False}))
    with pytest.raises(SystemExit, match="an option of --fit fragments"):
        FIT.check_default(argparse.Namespace(**{**vars(a), "fit": "ranker", "no_weights_py": True}))
    with pytest.raises(SystemExit, match="development datasets only"):  # the fit around GLACIER's term opens no file of the external check
        FIT.main_evaluation_evidence(argparse.Namespace(**{**vars(a), "datasets": list(FIT.DEV_DATASETS) + ["casmi2022_transfer"]}))
    assert [FIT.evidence_record_name(c, g) for c, g in (("probability", None), ("equal", None), ("equal", "tree"))] == \
        ["fit_evidence_evaluation.json", "fit_evidence_equal_centring.json", "fit_evidence_with_glacier.json"]


def test_the_rule_s_arithmetic_and_its_reads_once(monkeypatch, tmp_path):
    """combined_set.py: point 4's choice (refit only when the interval of refit - reuse is above zero), its molecules
    (natural products of folds 0 to 4 that neither model saw), point 6's three conditions per candidate (recorded,
    gating nothing since the user's decision of 15 November 2026), point 7's forecast per candidate whatever its
    conditions, the key row's difference between the candidates, and the order of the reads: the choice once, the
    development report of both candidates, the external check after them, its four runs before any check or read,
    and once; and point 8's reading of the two public scores, after the forecasts and once."""
    import argparse

    from pipeline.results.isomer_rank.scripts import combined_set as CS
    up = {"n": 100, "difference": 0.02, "interval": [0.001, 0.04]}
    level = {"n": 100, "difference": 0.01, "interval": [-0.001, 0.02]}
    assert CS.choose(up) == "refit" and CS.choose(level) == "reuse" and CS.choose({"n": 0}) == "reuse"
    ok = CS.verdict({"difference": 0.01, "interval": [-0.015, 0.03]}, {"difference": 0.0, "interval": [-0.019, 0.02]})
    assert ok["all_three_hold"] and "a submission proposed" in ok["under_the_rule_as_written"] and "15 November 2026" in ok["now"]
    for key, env in (({"difference": 0.01, "interval": [-0.021, 0.03]}, {"difference": 0.0, "interval": [-0.01, 0.02]}),
                     ({"difference": 0.01, "interval": [-0.01, 0.03]}, {"difference": 0.0, "interval": [-0.03, 0.02]}),
                     ({"difference": -0.001, "interval": [-0.01, 0.03]}, {"difference": 0.0, "interval": [-0.01, 0.02]})):
        v = CS.verdict(key, env)
        assert not v["all_three_hold"] and v["under_the_rule_as_written"] == "ranker-glacier stays the default and nothing else changes"
        assert "ranker-glacier stays the default" in v["now"]
    f = CS.forecast({"difference": 0.03, "interval": [0.01, 0.05]})
    assert f["forecast"] == round(0.392 + 0.57 * 0.03, 4) and f["range"] == [round(0.392 + 0.57 * 0.01, 4), round(0.392 + 0.57 * 0.05, 4)]
    assert "between the two candidates does not tell them apart" in f["reading_the_board"]
    b = CS.between({"n": 172, "difference": -0.01, "interval": [-0.03, 0.01]})
    assert b["times_factor"] == round(0.57 * -0.01, 4) and b["range"] == [round(0.57 * -0.03, 4), round(0.57 * 0.01, 4)]
    key = {"difference": 0.03, "interval": [0.01, 0.05]}  # forecast 0.4091, range 0.3977 to 0.4205
    g = CS.board_reading(0.422, f, key)  # 0.03 above ranker-glacier's 0.392 is a gain; outside the range
    assert g["reading"] == "a gain" and g["against_ranker_glacier"] == 0.03 and g["against_the_forecast"] == 0.0129 and g["inside_the_range"] is False
    assert g["share_of_the_key_row_s_difference"] == 1.0 and g["factor"] == 0.57
    g = CS.board_reading(0.408, f, key)
    assert g["reading"] == "within 0.03 of 0.392: not evidence either way" and g["inside_the_range"] is True and g["share_of_the_key_row_s_difference"] == 0.53
    assert CS.board_reading(0.362, f, key)["reading"] == "a loss" and CS.board_reading(0.363, f, key)["reading"].startswith("within 0.03")
    assert CS.board_reading(0.4, f, {"difference": 0.0})["share_of_the_key_row_s_difference"] is None
    assert CS.board_between({"reuse": 0.408, "refit": 0.409}, b) == {"board": 0.001, "forecast": b["times_factor"],
                                                                    "reading": "under 0.03: the board does not tell the two candidates apart"}
    assert CS.board_between({"reuse": 0.44, "refit": 0.41}, {})["reading"] == "reuse is higher by 0.03 or more"
    pop = pd.DataFrame({"fold": ["0", "1", "external_check", "2", "3"], "trained_on": [False, True, False, False, False],
                        "glacier_seen": [False, False, False, True, False]})
    assert CS.choice_molecules(pop).tolist() == [True, False, False, False, True]
    # the order of the reads
    ids = pd.Index([f"m{i}" for i in range(40)])
    popx = pd.DataFrame({"fold": [str(i % 5) for i in range(40)], "trained_on": False, "glacier_seen": False, "reachable": True, "no_reference_left": True,
                         "pubchem_only": False}, index=ids)
    rr = {k: pd.Series(np.linspace(0, 1, 40), index=ids) for k in ("reuse", "ranker-glacier", "ranker-fragments-analogues")}
    rr["refit"] = pd.Series(np.linspace(0, 1, 40) + np.where(np.arange(40) % 2, 0.1, 0.0), index=ids)  # refit above reuse on half the molecules
    firsts = {k: pd.DataFrame({"key": ["K"] * 40, "formula_key": 1}, index=ids) for k in rr}
    monkeypatch.setattr(CS, "reciprocal_ranks", lambda ds, runs, a: (popx, {k: rr[k] for k in runs}, {k: firsts[k] for k in runs},
                                                                    {k: {"path": str(v), "set": k} for k, v in runs.items()}))
    made, failed = [], []

    def run_one(candidate, ds, a):
        made.append((candidate, ds))
        if ds == "casmi2017" and not failed:
            failed.append(ds)
            raise SystemExit("the stage failed")  # a run that fails before the read: the read has not started
    monkeypatch.setattr(CS, "run_one", run_one)
    checked = []
    monkeypatch.setattr(CS, "check_run", lambda path, expect, pins=None: checked.append((str(path), expect)) or {"path": str(path)})
    monkeypatch.setattr(CS, "git_commit", lambda: "test")
    a = argparse.Namespace(record=str(tmp_path / "combined_set.json"), out=str(tmp_path), tree=str(tmp_path), fits=str(tmp_path / "fits"), evaluation=None)
    with pytest.raises(SystemExit, match="run `choose` first"):
        CS.cmd_report(a)
    with pytest.raises(SystemExit, match="run `choose` and `report` first"):
        CS.cmd_external(a)
    with pytest.raises(SystemExit, match="run `external` first"):  # the board is read against forecasts already written
        CS.cmd_board(a)
    CS.cmd_choose(a)
    rec = json.loads((tmp_path / "combined_set.json").read_text())
    assert rec["choice"]["chosen"] == "refit" and rec["choice"]["refit_minus_reuse"]["difference"] == 0.05  # recorded, deciding nothing
    assert set(rec["choice"]["runs_read"]) == set(CS.NATURAL_PRODUCTS)  # the record names the runs it read
    with pytest.raises(SystemExit, match="it is made once"):
        CS.cmd_choose(a)
    one = {**rec, "development": {"chosen": "reuse", "datasets": {}, "b_enveda": {}}}  # a report of one candidate (written before 15 November 2026)
    (tmp_path / "combined_set.json").write_text(json.dumps(one))
    with pytest.raises(SystemExit, match="run `report` again first"):
        CS.cmd_external(a)
    CS.cmd_report(a)
    rec = json.loads((tmp_path / "combined_set.json").read_text())
    dev = rec["development"]["datasets"]["enveda_natural_products"]
    assert set(rec["development"]["b_enveda"]) == set(CS.CANDIDATES) and rec["development"]["b_enveda"]["refit"]["difference"] > 0
    assert {"reuse_against_ranker_glacier", "refit_against_ranker_glacier", "ranker_fragments_analogues_against_ranker_glacier",
            "refit_against_reuse", "first_guess"} <= set(dev) and set(dev["first_guess"]) == set(CS.CANDIDATES)
    with pytest.raises(SystemExit, match="run `weights` first"):  # the refit's weights of the external check are written first
        CS.cmd_external(a)
    (tmp_path / "weights" / "refit_all").mkdir(parents=True)
    for ds in CS.EXTERNAL:
        (tmp_path / "weights" / "refit_all" / f"{ds}.parquet").write_bytes(b"")
    with pytest.raises(SystemExit, match="the stage failed"):
        CS.cmd_external(a)
    rec = json.loads((tmp_path / "combined_set.json").read_text())
    assert "external_read_started" not in rec and "external" not in rec and not checked  # the runs come before any check or read
    made.clear()
    CS.cmd_external(a)
    assert made == [(c, ds) for ds in CS.EXTERNAL for c in CS.CANDIDATES]  # both candidates' runs, on both datasets
    assert len(checked) == 4 * len(CS.EXTERNAL)
    for p_, e in checked:
        label = p_.split("isomer_rank_")[1].replace("_twins_run", "").replace("_", "-")
        assert e == ({"set": CS.REUSE} if label == "reuse" else {"file": CS.weights_of("refit", Path(p_).parent.name, a)} if label == "refit" else {"set": label})
    rec = json.loads((tmp_path / "combined_set.json").read_text())
    assert set(rec["verdict"]) == set(rec["forecast"]) == set(CS.CANDIDATES)
    assert rec["verdict"]["reuse"]["c_key_row_difference_above_zero"] is False and not rec["verdict"]["reuse"]["all_three_hold"]
    assert rec["forecast"]["reuse"]["forecast"] == 0.392  # written whatever the conditions say
    assert rec["verdict"]["refit"]["c_key_row_difference_above_zero"] is True and rec["forecast"]["refit"]["forecast"] > 0.392
    key = rec["external"]["datasets"]["casmi2022_transfer"]["refit_against_reuse"]["key_row"]
    assert rec["between_the_candidates"]["refit_minus_reuse"] == key and rec["between_the_candidates"]["times_factor"] == round(0.57 * key["difference"], 4)
    assert rec["external_read_started"] and set(rec["external"]["runs_read"]) == set(CS.EXTERNAL)
    page = (tmp_path / "combined_set.md").read_text()
    assert "## The runs read" in page and "Between the candidates" in page and f"`{CS.REFIT_SET}`" in page
    with pytest.raises(SystemExit, match="it is read once"):
        CS.cmd_external(a)
    with pytest.raises(SystemExit, match="is not read again"):  # point 6 (b) is not read again after the external read
        CS.cmd_report(a)
    with pytest.raises(SystemExit, match="--reuse-score and --refit-score"):
        CS.cmd_board(a)
    a.reuse_score, a.refit_score, a.submissions = 0.408, 0.43, "two notebooks"
    before = (tmp_path / "combined_set.json").read_text()
    CS.cmd_board(a)
    scored = json.loads((tmp_path / "combined_set.json").read_text())
    assert {k: v for k, v in scored.items() if k != "board"} == json.loads(before)  # nothing else in the record moves
    assert scored["board"]["candidates"]["refit"]["reading"] == "a gain" and scored["board"]["candidates"]["reuse"]["reading"].startswith("within 0.03")
    assert scored["board"]["candidates"]["reuse"]["share_of_the_key_row_s_difference"] is None  # reuse's key row did not move in this test
    assert scored["board"]["refit_minus_reuse"]["board"] == 0.022 and scored["board"]["submissions"] == "two notebooks"
    page = (tmp_path / "combined_set.md").read_text()
    assert "## The public board" in page and "Between the candidates on the board" in page and "| 0.430 | +0.038 | a gain |" in page
    with pytest.raises(SystemExit, match="they are recorded once"):
        CS.cmd_board(a)
    started = {k: v for k, v in rec.items() if k not in ("external", "verdict", "forecast", "between_the_candidates")}
    (tmp_path / "combined_set.json").write_text(json.dumps(started))  # a read that started and did not finish
    with pytest.raises(SystemExit, match="it is read once"):
        CS.cmd_external(a)


def test_the_external_read_keeps_each_dataset_s_readings_when_a_later_step_fails(monkeypatch, tmp_path):
    """combined_set.py external: each dataset's readings are written to the record as soon as they are read, so that a
    failure after them (the next dataset, the conditions, the page) cannot lose a read that counts as made."""
    import argparse

    from pipeline.results.isomer_rank.scripts import combined_set as CS
    ids = pd.Index([f"m{i}" for i in range(10)])
    pop = pd.DataFrame({"fold": "external_check", "trained_on": False, "glacier_seen": False, "reachable": True, "no_reference_left": True,
                        "pubchem_only": False}, index=ids)
    rr = {k: pd.Series(np.linspace(0, 1, 10), index=ids) for k in (*CS.CANDIDATES, *CS.SHIPPED)}
    firsts = {k: pd.DataFrame({"key": ["K"] * 10, "formula_key": 1}, index=ids) for k in rr}

    def reciprocal_ranks(ds, runs, a):
        if ds == CS.EXTERNAL[1]:
            raise RuntimeError("a failure after the first dataset was read")
        return pop, {k: rr[k] for k in runs}, {k: firsts[k] for k in runs}, {k: {"path": str(v), "set": k} for k, v in runs.items()}
    monkeypatch.setattr(CS, "reciprocal_ranks", reciprocal_ranks)
    monkeypatch.setattr(CS, "run_one", lambda candidate, ds, a: 0.0)
    monkeypatch.setattr(CS, "check_run", lambda path, expect, pins=None: {"path": str(path)})
    monkeypatch.setattr(CS, "git_commit", lambda: "test")
    a = argparse.Namespace(record=str(tmp_path / "combined_set.json"), out=str(tmp_path), tree=str(tmp_path), fits=str(tmp_path / "fits"), evaluation=None)
    (tmp_path / "weights" / "refit_all").mkdir(parents=True)
    for ds in CS.EXTERNAL:
        (tmp_path / "weights" / "refit_all" / f"{ds}.parquet").write_bytes(b"")
    level = {"n": 1, "base": 0.5, "new": 0.5, "difference": 0.0, "interval": [0.0, 0.0], "higher": 0, "lower": 0}
    (tmp_path / "combined_set.json").write_text(json.dumps({"choice": {"chosen": "reuse", "date": "d", "molecules": {}, "refit_minus_reuse": {"n": 0}}, "development": {
        "candidates": list(CS.CANDIDATES), "datasets": {}, "b_enveda": {c: level for c in CS.CANDIDATES}}}))
    with pytest.raises(RuntimeError, match="after the first dataset"):
        CS.cmd_external(a)
    rec = json.loads((tmp_path / "combined_set.json").read_text())
    assert rec["external_read_started"] and list(rec["external"]["datasets"]) == [CS.EXTERNAL[0]] and "verdict" not in rec
    assert set(rec["external"]["datasets"][CS.EXTERNAL[0]]) >= {"reuse_against_ranker_glacier", "refit_against_ranker_glacier", "refit_against_reuse"}
    with pytest.raises(SystemExit, match="it is read once"):  # the read counts as made: its readings are kept, it is not made again
        CS.cmd_external(a)


def test_the_rule_reads_only_the_runs_it_names(monkeypatch, tmp_path):
    """combined_set.check_run: a run is read only with the library on and the query's own twins hidden, of the expected
    set of weights, or of the refit's weights file as it is now (a run of earlier weights is refused) with point 3's
    centring and pooling; write_refit_all refuses a fit that is not point 3's; the record's default is the committed
    one."""
    import argparse

    from pipeline.results.isomer_rank.scripts import combined_set as CS
    good = {"config": {"weights_set": CS.REUSE, "weights": {"per_molecule": False}, "configuration": {"centring": "probability", "pooling": "weighted-mean"}},
            "input": {"reference": {"path": "r"}, "hide": {"path": "/x/hide_twins.parquet"}}, "git_commit": "g"}

    def run(name, rec):
        d = tmp_path / name
        d.mkdir()
        (d / "record.json").write_text(json.dumps(rec))
        return d
    assert CS.check_run(run("reuse", good), {"set": CS.REUSE})["set"] == CS.REUSE
    with pytest.raises(SystemExit, match="not of"):
        CS.check_run(run("other", {**good, "config": {**good["config"], "weights_set": "ranker-glacier"}}), {"set": CS.REUSE})
    with pytest.raises(SystemExit, match="library on"):
        CS.check_run(run("nolib", {**good, "input": {"reference": None, "hide": None}}), {"set": CS.REUSE})
    with pytest.raises(SystemExit, match="twins hidden"):
        CS.check_run(run("noref", {**good, "input": {"reference": {"path": "r"}, "hide": {"path": "/x/hide_noref.parquet"}}}), {"set": CS.REUSE})
    with pytest.raises(SystemExit, match="no run there"):
        CS.check_run(tmp_path / "missing", {"set": CS.REUSE})
    w = tmp_path / "w.parquet"
    pd.DataFrame({"molecule_id": ["m1"], "f": [1.0]}).to_parquet(w, index=False)
    pins = {"centring": "equal", "pooling": "weighted-mean"}
    refit = {**good, "config": {"weights_set": str(w), "weights": {"per_molecule": True, "path": str(w), "sha256": CS.sha256(w)},
                                "configuration": {"centring": "equal", "pooling": "weighted-mean"}}}
    assert CS.check_run(run("refit", refit), {"file": str(w)}, pins)["weights_sha256"] == CS.sha256(w)
    with pytest.raises(SystemExit, match="are not point 3's"):
        CS.check_run(run("refit_p", {**refit, "config": {**refit["config"], "configuration": {"centring": "probability"}}}), {"file": str(w)}, pins)
    pd.DataFrame({"molecule_id": ["m1"], "f": [2.0]}).to_parquet(w, index=False)  # the weights fitted again after the run
    with pytest.raises(SystemExit, match="as it is now"):
        CS.check_run(tmp_path / "refit", {"file": str(w)}, pins)
    # the pins come from the dated verdicts; a fit record that is not point 3's refit is refused
    assert CS.pins() == {"centring": "equal", "pooling": "weighted-mean", "c": W.COMBINER["ranker-glacier"]["c"]}
    fits = tmp_path / "fits" / "joint_ana"
    fits.mkdir(parents=True)
    pd.DataFrame({"molecule_id": ["m1"], "a": 1.0, "lambda": 0.1, "q": 1 / 3, "b": 2.0, "c": 17.767}).to_parquet(fits / "enveda_natural_products.parquet")
    rec = {"glacier": {"c": W.COMBINER["ranker-glacier"]["c"]}, "centring": "probability", "pooling": "weighted-mean",
           "sets": {"ranker-fragments-analogues": {"all": {"f": 1.0, "l": 0.1, "an": 1.0}}}}
    (tmp_path / "fit.json").write_text(json.dumps(rec))
    a = argparse.Namespace(fit_record=str(tmp_path / "fit.json"), fits=str(tmp_path / "fits"), out=str(tmp_path / "out"), tree=str(tmp_path / "tree"))
    with pytest.raises(SystemExit, match="is not point 3's refit"):
        CS.write_refit_all(a)
    assert not (tmp_path / "out").exists()
    seen = []  # the record the guards read is, by default, the committed one
    monkeypatch.setattr(CS, "cmd_choose", lambda a: seen.append(a.record))
    monkeypatch.setattr(sys, "argv", ["combined_set.py", "choose"])
    CS.main()
    assert seen == [str(ROOT / "pipeline" / "results" / "isomer_rank" / "combined_set.json")]


def test_the_refit_set_is_written_from_its_fit_record(monkeypatch, tmp_path, capsys):
    """ranker-glacier-fragments-analogues (section 7a's refit as a named set, the user's decision of 15 November 2026)
    is what fit.py --refit-set writes from the committed record of its fit: c and GLACIER's constants as ranker-glacier
    holds them, f, l and an fitted on every development fold, the term constants as ranker-fragments-analogues holds
    them, the equal centring; the default since the user's decisions of 16 to 17 November 2026. The writer refuses a record that is not the rule's refit; a later fit
    keeps the set as it keeps ranker-glacier; a weights file still takes its constants from the single-term sets."""
    from pipeline.isomer_rank import combiner as CB
    name, path = FIT.GLACIER_FRAGMENTS_SET, FIT.GLACIER_FRAGMENTS_RECORD
    rec = json.loads(path.read_text())
    assert W.COMBINER[name] == FIT.glacier_fragments_block(rec, path.relative_to(ROOT))  # every number from the record and the shipped sets
    G, A, R_ = W.COMBINER["ranker-glacier"], W.COMBINER["ranker-fragments-analogues"], W.COMBINER["ranker"]
    block = W.COMBINER[name]
    full = rec["sets"]["ranker-fragments-analogues"]["all"]
    assert (block["f"], block["l"], block["an"]) == (full["f"], full["l"], full["an"]) and block["centring"] == "equal"
    assert all(block[k] == G[k] for k in ("c", *FIT.GLACIER_CONSTANTS)) and all(block[k] == A[k] for k in FIT.TERM_CONSTANTS)
    assert block["fitted_on"] == {k: R_[k] for k in CB.FITTED_ON} and W.DEFAULT != name  # the default from 17 to 18 November 2026
    cfg = CB.configure(name, ["m1"], 1 / 3, **QUIET)
    assert cfg.scorers == tuple(k for k in CB.SCORERS if k not in CB.SECOND_PASS and k != "emb") and cfg.centring == "equal" and cfg.shortlist == 100 and \
        cfg.weights["glacier"] == G["c"]
    assert cfg.glacier == {k: G[k] for k in ("glacier_sha256", "adduct", "energy_ev", "instrument")} and cfg.eps == {"frag": A["eps"], "ana": A["analogue_eps"]}
    assert (CB.holder("c"), CB.holder("f"), CB.holder("an")) == ("ranker-glacier", "ranker-fragments", "ranker-fragments-analogues")
    with pytest.raises(ValueError, match="both weigh"):
        CB.configure(f"ranker-glacier+{name}", ["m1"], 1 / 3, **QUIET)
    # refused: a record that is not the rule's refit, or that names other constants than the shipped sets'
    for change, why in (({"centring": "probability"}, "not point 3's refit"), ({"glacier": None}, "not a fit around GLACIER's term"),
                        ({"glacier": {**rec["glacier"], "glacier_sha256": "0" * 64}}, "GLACIER's checkpoint"),
                        ({"eps": {"frag": 0.1, "ana": 0.05}}, "the term constants"), ({"fit_datasets": list(FIT.DEV_DATASETS)}, "the datasets fitted on"),
                        ({"ranker": {**rec["ranker"], "b": 1.0}}, "the ranker set's weights")):
        bad = {k: v for k, v in {**rec, **change}.items() if v is not None}
        with pytest.raises(SystemExit, match=why):
            FIT.glacier_fragments_block(bad, "x.json")
    # the writer reproduces the shipped set files; a later fit keeps the set as it keeps ranker-glacier
    d = shipped_sets_copy(monkeypatch, tmp_path)
    FIT.write_glacier_fragments_set(path)
    assert same_files(d, ROOT / "pipeline" / "isomer_rank" / "weight_sets")
    # --refit-set --default NAME changes the default alone (it made this set the default, 17 November 2026)
    FIT.write_glacier_fragments_set(path, default="ranker-glacier")
    assert W.read_stage(d)["default"] == "ranker-glacier" and W.read_sets(d) == W.COMBINER
    FIT.write_glacier_fragments_set(path, default=W.DEFAULT)  # back to the shipped default (another set since 18 November 2026)
    assert same_files(d, ROOT / "pipeline" / "isomer_rank" / "weight_sets")
    FIT.write_weights_py({"ranker-fragments-analogues": {**A, "f": A["f"] + 1.0}})
    sets = W.read_sets(d)
    assert sets[name] == block and sets["ranker-fragments-analogues"]["f"] == A["f"] + 1.0 and W.read_stage(d)["default"] == W.DEFAULT
    FIT.write_weights_py({"ranker": {**R_, "b": R_["b"] + 1.0}}, default="ranker")  # a new ranker set drops it with ranker-glacier
    sets = W.read_sets(d)
    assert name not in sets and "ranker-glacier" not in sets
    # the command line: --refit-set fits nothing and takes no --fit; without it, --fit is required
    for argv, why in ((["fit.py", "--refit-set", "--fit", "ranker"], "takes no --fit"), (["fit.py"], "required: --fit")):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit):
            FIT.main()
        assert why in capsys.readouterr().err


def test_the_notebook_runs_a_combined_name_and_the_refit_set():
    """kaggle_upload.notebook_set takes shipped sets combined by name as combiner.combined merges them (and refuses what
    it refuses), so that the notebook of the candidate "reuse" attaches the ranker's dataset (with GLACIER's
    checkpoint) and the analogue structures'; the named set ranker-glacier-fragments-analogues attaches the same; the
    notebook resolves both names and finds what each needs (notebook.inputs); kaggle_upload imports nothing of the
    pipeline."""
    import re
    sys.path.insert(0, str(ROOT / "pipeline" / "deploy"))
    import kaggle_upload as K

    from pipeline.isomer_rank import combiner as CB
    nb = load_notebook()
    reuse = "ranker-glacier+ranker-fragments-analogues"
    keys = ("a", "lambda", "b", "c", "f", "l", "an", "centring", "shortlist", "ranker_file", "glacier_sha256", "eps", "analogue_eps", "power", "pooling")
    for name in (reuse, "ranker-fragments-analogues+ranker-glacier", FIT.GLACIER_FRAGMENTS_SET):
        k, w = K.notebook_set(name), CB.resolve(name)
        assert {x: k.get(x) for x in keys} == {x: w.get(x) for x in keys}
        assert K.attached(k) == [d for d in K.DATASETS if d not in ("embedding", "obtainable")]
        assert nb.inputs(w) == {"checkpoint": W.COMBINER["ranker"]["ranker_file"], "checkpoints": [], "glacier": True, "structures": True, "embedding": False,
                                "obtainable": False}
    assert K.notebook_set(reuse)["combined_from"] == ["ranker-glacier", "ranker-fragments-analogues"] and K.notebook_set(reuse)["name"] == reuse
    assert "analogue" not in K.attached(K.notebook_set("ranker-glacier")) and K.attached(K.notebook_set("formula-only")) == ["index", "reference", "code"]
    assert nb.inputs(CB.resolve("ranker-glacier"))["structures"] is False
    assert nb.inputs(CB.resolve("formula-only")) == {"checkpoint": None, "checkpoints": [], "glacier": False, "structures": False, "embedding": False,
                                                     "obtainable": False}
    for bad in ("ranker-glacier+ranker-glacier", "ranker-fragments+ranker-fragments-analogues", "formula-only+ranker-glacier", "ranker+ranker-glacier",
                "ranker-glacier+no-such-set", "ranker-glacier+", f"ranker-glacier+{FIT.GLACIER_FRAGMENTS_SET}"):
        with pytest.raises(ValueError):
            CB.resolve(bad)
        with pytest.raises(SystemExit):
            K.notebook_set(bad)
    assert "\nWEIGHTS = 'ranker-glacier+ranker-fragments-analogues'  # set by" in K.notebook_source(reuse)
    src = (ROOT / "pipeline" / "deploy" / "kaggle_upload.py").read_text()
    assert not re.search(r"^\s*(from|import)\s+pipeline\b(?!\.(?:paths|config)\b)", src, re.M) and K.JOIN == CB.JOIN and set(K.LETTERS) == set(CB.WEIGHT.values())


def test_the_order_is_one_rule_and_can_set_shortlisted_candidates_first():
    """score.order: library hits first, then the score, ties by the formula's rank, then the candidates' order, for
    every set. With `shortlisted`: after the library hits, every shortlisted row before every other one whatever their
    scores; combiner.order applies it only for a set that asks for it (none ships)."""
    import dataclasses

    from pipeline.isomer_rank import combiner as CB
    mol = np.zeros(4, int)
    s = np.array([-2.0, 1.0, 0.5, 3.0])
    fr = np.ones(4, int)
    lib = np.array([np.nan, np.nan, np.nan, 0.9])
    short = np.array([True, False, True, False])
    assert SC.order(mol, s, fr)[0].tolist() == [3, 1, 2, 0]
    assert SC.order(mol, [1.0, 1.0, 0.5, 0.0], [2, 1, 1, 1])[0].tolist() == [1, 0, 2, 3]  # a tie: the formula's rank, then the candidates' order
    assert SC.order(mol, s, fr, shortlisted=short)[0].tolist() == [2, 0, 3, 1]
    assert SC.order(mol, s, fr, lib, shortlisted=short)[0].tolist() == [3, 2, 0, 1]  # the library hit first, shortlisted or not
    two = np.array([0, 0, 1, 1])
    assert SC.order(two, s, fr, shortlisted=short)[0].tolist() == [0, 1, 2, 3]  # within each molecule
    cfg = CB.configure("formula-only", ["m1"], 1 / 3, **QUIET)
    assert all(not CB.configure(n, ["m1"], 1 / 3, **QUIET).shortlisted_first for n in CB.names())
    assert CB.order(cfg, mol, s, fr, None, SC.CUTOFF)[0].tolist() == [3, 1, 2, 0]
    on = dataclasses.replace(cfg, shortlisted_first=True)
    assert CB.order(on, mol, s, fr, None, SC.CUTOFF, short=np.flatnonzero(short))[0].tolist() == [2, 0, 3, 1]
    with pytest.raises(ValueError, match="needs a shortlist"):
        CB.order(on, mol, s, fr, None, SC.CUTOFF)


def test_the_no_cosine_rule_scores_a_molecule_by_the_formula_only_weights_and_keeps_glacier_s_term(monkeypatch):
    """combiner.no_cosine_rule: a molecule without a ranker cosine takes the formula-only set's a and lambda and b 0,
    in the combiner and in the shortlist alike; its spectral column is null; GLACIER's term applies to it over its
    shortlist by that score; the other molecules are scored as before."""
    from pipeline.isomer_rank import combiner as CB
    from pipeline.isomer_rank import shortlist as SL
    glacier_setting(monkeypatch, shortlist=2)
    cfg = CB.configure("ranker-glacier", ["m0", "m1"], 1 / 3, **QUIET)
    F_, R_ = CB.resolve("formula-only"), CB.resolve("ranker")
    mol = np.array([0, 0, 0, 1, 1, 1])
    ann = np.array([True, False, True, True, False, False])
    llr = np.array([0.0, -0.5, -1.0, 0.0, -0.2, -3.0])
    pmid, patent = np.array([10, 0, 1000, 3, 0, 0]), np.zeros(6)
    cos = np.array([np.nan, np.nan, np.nan, 0.2, 0.6, 0.1])  # as fill_missing_cosines leaves a molecule without any
    without = np.array([True, False])
    ruled, cos2 = CB.no_cosine_rule(cfg, without, cos, mol)
    assert np.array_equal(cos2, np.r_[0.0, 0.0, 0.0, cos[3:]])
    assert ruled.weights["formula"].tolist() == [F_["a"], R_["a"]] and ruled.weights["cosine"].tolist() == [0.0, R_["b"]]
    assert ruled.lam.tolist() == [F_["lambda"], R_["lambda"]] and ruled.shortlist_weights["a"] is ruled.weights["formula"]
    assert CB.no_cosine_rule(cfg, np.array([False, False]), cos, mol)[0] is cfg
    sw = ruled.shortlist_weights
    s1 = SC.terms(ann, mol, llr, pmid, patent, sw["a"], sw["lambda"], 1 / 3, 2, cosine=cos2, b=sw["b"])["score"]
    short = SL.rows(mol, s1, np.ones(6, int), ruled.shortlist)
    glacier = np.full(6, np.nan)
    glacier[short] = 0.5
    prior = SC.prior(ann, mol, pmid, patent, ruled.lam, 1 / 3, 2)
    cols, total = CB.combine(ruled, prior, {"formula": llr, "cosine": cos2, "glacier": glacier}, mol, without)
    assert np.isnan(cols["spectral"][:3]).all() and np.array_equal(cols["spectral"][3:], R_["b"] * cos[3:])
    t0 = SC.terms(ann[:3], np.zeros(3, int), llr[:3], pmid[:3], patent[:3], F_["a"], F_["lambda"], 1 / 3, 1)["score"]  # molecule 0 by the formula-only set
    assert np.allclose(s1[:3], t0, rtol=0, atol=1e-12)
    assert np.allclose(total, s1 + np.nan_to_num(W.COMBINER["ranker-glacier"]["c"] * glacier), rtol=0, atol=1e-12)
    assert (~np.isnan(cols["simulated"][:3])).sum() == 2  # GLACIER's term on molecule 0's two shortlisted rows


@pytest.mark.slow
@needs_checkpoint
def test_a_set_computes_only_the_scorers_it_weighs(tiny_chain, tiny_reference, ranker, monkeypatch, tmp_path):
    """The ranker with GLACIER's term computes no fragments or analogues and needs no analogue structures; the
    fragment set no analogues and no GLACIER; the ranker alone none of the three."""
    from pipeline.isomer_rank import scorers as SR
    d, spectra, _ = tiny_chain
    cand = d / "run" / "formula_to_isomer"
    w1 = ranker_weights(tmp_path)
    called = []
    for name in ("fragments", "analogues", "glacier_cosine"):
        real = getattr(SR, name)
        monkeypatch.setattr(SR, name, lambda *a, _n=name, _r=real, **k: (called.append(_n), _r(*a, **k))[1])
    store = write_store(tmp_path / "store", {s: (np.array([30.0, 40.0]), np.array([1.0, 0.5])) for s in set(pd.read_parquet(cand / "candidates.parquet").smiles)})
    kw = dict(ranker=ranker, processes=1, structures=tmp_path / "no such structures.parquet", analogue_reference=tmp_path / "no such reference", **QUIET)
    rec = IR.run(cand, spectra, tmp_path / "g", None, weights=glacier_file(tmp_path), simulations=[store], simulation_cache=False, **kw)
    assert called == ["glacier_cosine"] and rec["config"]["configuration"]["scorers"] == ["formula", "cosine", "glacier"]
    assert rec["config"]["fragment"] is None and rec["config"]["analogue"] is None
    called.clear()
    pd.read_parquet(w1).assign(f=1.0, l=0.5).to_parquet(tmp_path / "w2.parquet", index=False)
    rec = IR.run(cand, spectra, tmp_path / "t2", None, weights=tmp_path / "w2.parquet", **kw)
    assert called == ["fragments"] and rec["config"]["configuration"]["scorers"] == ["formula", "cosine", "frag", "loss"]
    called.clear()
    rec = IR.run(cand, spectra, tmp_path / "t1", None, weights=w1, **kw)
    assert called == [] and rec["config"]["configuration"]["shortlist"] is None


@pytest.mark.slow
@needs_checkpoint
def test_the_stage_adds_natural_product_likeness_to_the_prior_of_the_shortlist(tiny_chain, tiny_reference, ranker, tmp_path):
    """A weights file with np (the scorer of the set ranker-glacier-fragments-analogues-nplike): the stage adds np times
    each shortlisted candidate's NP-likeness (structure_prior.py) to the prior once the shortlist is drawn, writes it in
    the prior column and the score, and records it; with np 0 nothing is computed and the output is the ranker's."""
    pytest.importorskip("rdkit")
    from pipeline.isomer_rank import structure_prior as SP
    d, spectra, _ = tiny_chain
    cand = d / "run" / "formula_to_isomer"
    w1 = ranker_weights(tmp_path)
    pd.read_parquet(w1).assign(np=0.7).to_parquet(tmp_path / "wn.parquet", index=False)
    kw = dict(ranker=ranker, processes=1, **QUIET)
    base = IR.run(cand, spectra, tmp_path / "t1", None, weights=w1, **kw)
    rec = IR.run(cand, spectra, tmp_path / "tn", None, weights=tmp_path / "wn.parquet", **kw)
    assert base["config"].get("natural_product_likeness") is None and "np" not in base["config"]["configuration"]["scorers"]
    info = rec["config"]["natural_product_likeness"]
    assert rec["config"]["configuration"]["scorers"] == ["formula", "cosine", "np"] and info["np"] == "per molecule" and info["without_a_value"] == 0
    a = pd.read_parquet(tmp_path / "t1" / "ranked.parquet").set_index(["molecule_id", "key"])
    b = pd.read_parquet(tmp_path / "tn" / "ranked.parquet").set_index(["molecule_id", "key"])
    assert info["rows"] >= len(b)  # every candidate of the tiny chain is in its molecule's first 100
    both = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
    assert len(both) == len(a) == len(b)
    added = 0.7 * SP.columns(both.smiles_a.tolist(), 1)[:, 0]
    assert np.allclose(both.prior_b - both.prior_a, added) and np.allclose(both.score_b - both.score_a, added)
    assert np.allclose(both.formula_b, both.formula_a) and np.allclose(both.spectral_b, both.spectral_a)
    for m, g in b.reset_index().groupby("molecule_id"):
        assert g.sort_values("rank").score.is_monotonic_decreasing or g.promoted.any()


@pytest.mark.slow
@needs_checkpoint
def test_the_stage_divides_each_class_s_share_by_natural_product_likeness(tiny_chain, tiny_reference, ranker, monkeypatch, tmp_path):
    """A set with the class-share form (np_annotated, np_pubchem_only): the stage's prior is score.prior with
    structure_prior.share_spread of every candidate's NP-likeness, the record holds it, and the other columns are the
    ranker set's."""
    pytest.importorskip("rdkit")
    from pipeline.isomer_rank import combiner as CB
    from pipeline.isomer_rank import structure_prior as SP
    d, spectra, _ = tiny_chain
    cand = d / "run" / "formula_to_isomer"
    R_ = W.COMBINER["ranker"]
    other = dict(W.COMBINER)
    other["share-test"] = {"extends": "ranker", "np_annotated": 0.5, "np_pubchem_only": 2.0, "np_before_shortlist": True,
                           "fitted_on": {k: R_[k] for k in CB.FITTED_ON}}
    monkeypatch.setattr(W, "COMBINER", other)
    kw = dict(ranker=ranker, processes=1, **QUIET)
    base = IR.run(cand, spectra, tmp_path / "r", None, weights="ranker", **kw)
    rec = IR.run(cand, spectra, tmp_path / "s", None, weights="share-test", **kw)
    info = rec["config"]["natural_product_likeness_share"]
    assert (info["np_annotated"], info["np_pubchem_only"], info["before_shortlist"]) == (0.5, 2.0, True) and info["without_a_value"] == 0
    a = pd.read_parquet(tmp_path / "r" / "ranked.parquet").set_index(["molecule_id", "key"])
    b = pd.read_parquet(tmp_path / "s" / "ranked.parquet").set_index(["molecule_id", "key"])
    both = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
    assert len(both) == len(a) == len(b)
    assert np.allclose(both.formula_b, both.formula_a) and np.allclose(both.spectral_b, both.spectral_a)
    assert np.allclose(both.score_b - both.prior_b, both.score_a - both.prior_a)
    c = pd.read_parquet(cand / "candidates.parquet").drop_duplicates(["molecule_id", "key"])
    mol = pd.factorize(c.molecule_id)[0]
    ann = SC.annotated({f: c[f].fillna(False).to_numpy(bool) for f in SC.ANNOTATION_FLAGS})
    sp = SP.share_spread(mol, ann, SP.columns(c.smiles.tolist(), 1, sa=False)[:, 0], 0.5, 2.0)
    want = pd.Series(SC.prior(ann, mol, c.pmid_count.to_numpy(), c.patent_count.to_numpy(), R_["lambda"], SC.Q, mol.max() + 1, spread=sp),
                     index=pd.MultiIndex.from_arrays([c.molecule_id, c.key]))
    assert np.allclose(both.prior_b, want.reindex(both.index).to_numpy())


def test_first_rows_of_an_order():
    from pipeline.isomer_rank import simulated as SIM
    assert SIM.first_rows(np.array([0, 0, 0, 1, 1]), np.array([2, 0, 1, 4, 3]), 2).tolist() == [0, 2, 3, 4]


def test_the_fragment_sets_hold_no_glacier_weight():
    """The two fragment sets were fitted on the ranker's score without GLACIER's term: neither holds its weight, and
    neither computes it."""
    from pipeline.isomer_rank import combiner as CB
    for name in ("ranker-fragments", "ranker-fragments-analogues"):
        assert "c" not in CB.resolve(name) and "glacier" not in CB.configure(name, ["m1"], 1 / 3, **QUIET).scorers
    assert "glacier" in CB.configure("ranker-glacier", ["m1"], 1 / 3, **QUIET).scorers


def test_the_evidence_tables_and_fit_refuse_a_run_with_glacier_s_term(tmp_path):
    """fragment_term.table, analogue_term.table and fit.evidence_table read the ranker's score without GLACIER's term:
    a run that carries it is refused, as a run with the library on or of other scorers is; a record of before
    14 November 2026 (its `tier` field and no set's name) is read as that field said."""
    from pipeline.isomer_rank import analogue_term as AT
    from pipeline.isomer_rank import fragment_term as FT
    run = tmp_path / "shipped" / "d" / FIT.RANKER_RUN
    run.mkdir(parents=True)
    plain = {"config": {"weights_set": "ranker", "keep": 100, "simulated": None, "configuration": {"scorers": ["formula", "cosine"]},
                        "weights": {"per_molecule": False, **{k: W.COMBINER["ranker"][k] for k in ("a", "lambda", "b")}}},
             "input": {"reference": None, "ranker": {"sha256": W.COMBINER["ranker"]["ranker_sha256"]}}}
    FT.check_ranker_run(plain, run)
    FT.check_ranker_run({**plain, "config": {k: v for k, v in plain["config"].items() if k not in ("weights_set", "configuration")} | {"tier": 1}}, run)
    glacier = {**plain, "config": {**plain["config"], "simulated": {"c": 17.767, "top": 100},
                                   "configuration": {"scorers": ["formula", "cosine", "glacier"]}}}
    (run / "record.json").write_text(json.dumps(glacier))
    for call in (lambda: FT.table(run, tmp_path / "no spectra"), lambda: AT.table(run, tmp_path / "no spectra", None),
                 lambda: FIT.evidence_table(None, tmp_path / "shipped", tmp_path, tmp_path, datasets=["d"])):
        with pytest.raises(ValueError, match="carries GLACIER's term"):
            call()
    with pytest.raises(ValueError, match="carries GLACIER's term"):  # an old record: the ranker with the term
        FT.check_ranker_run({**plain, "config": {"tier": 1, "keep": 100, "simulated": {"c": 17.767}}}, run)
    for bad in ({"configuration": {"scorers": ["formula", "cosine", "frag", "loss"]}}, {"keep": 25}):
        with pytest.raises(ValueError, match="needs a run of the ranker's weights"):
            FT.check_ranker_run({**plain, "config": {**plain["config"], **bad}}, run)
    with pytest.raises(ValueError, match="needs a run of the ranker's weights"):
        FT.check_ranker_run({**plain, "input": {**plain["input"], "reference": {"path": "x"}}}, run)
    # a tree written before 14 November 2026 (the shipped evidence weights' own inputs) names the run by its old name:
    # the fit reads it there, and refuses it all the same when it carries GLACIER's term
    old = tmp_path / "before" / "d" / FIT.RANKER_RUN_BEFORE
    old.mkdir(parents=True)
    assert FIT.ranker_run(tmp_path / "before", "d") == old and FIT.ranker_run(tmp_path / "shipped", "d") == run
    (old / "record.json").write_text(json.dumps({**plain, "config": {"tier": 1, "keep": 100, "simulated": {"c": 17.767}}}))
    with pytest.raises(ValueError, match="carries GLACIER's term"):
        FIT.evidence_table(None, tmp_path / "before", tmp_path, tmp_path, datasets=["d"])


def test_the_refit_runs_the_ranker_without_glacier_s_term_and_says_what_its_check_shows(monkeypatch, tmp_path):
    """evaluation_refit.py runs every variant without GLACIER's term: `shipped` as the set `ranker`, the others from
    their weights files (whose columns name their scorers; a file with GLACIER's weight is refused); and its page
    states what the shipped variant's check counted."""
    import argparse

    from pipeline.isomer_rank import stage
    from pipeline.results.isomer_rank.scripts import evaluation_refit as ER
    calls = []
    monkeypatch.setattr(stage, "run", lambda *a, **kw: calls.append(kw))
    wdir = tmp_path / "w"
    for v, extra in (("joint_frag", {"f": 1.0, "l": 0.5}), ("joint_ana", {"f": 1.0, "l": 0.5, "an": 2.0}), ("with_c", {"c": 1.0})):
        (wdir / v).mkdir(parents=True)
        pd.DataFrame({"molecule_id": ["m1"], "a": 1.0, "lambda": 0.1, "b": 2.0, "q": 1 / 3, **extra}).to_parquet(wdir / v / "d.parquet", index=False)
    a = argparse.Namespace(out=str(tmp_path), weights=str(wdir), runs=str(tmp_path / "r"), spectra_runs=str(tmp_path / "r"),
                           caches=str(tmp_path / "c"), processes=1, reference=None, structures=None)
    for variant in ("shipped", "joint_frag", "joint_ana"):
        ER.stage_run(variant, "d", a, lambda *x: None)
    assert [kw["weights"] for kw in calls] == ["ranker", wdir / "joint_frag" / "d.parquet", wdir / "joint_ana" / "d.parquet"]
    assert "analogue_hide" in calls[2] and "analogue_hide" not in calls[1] and all("simulated" not in kw for kw in calls)
    with pytest.raises(SystemExit, match="holds its weight c"):
        ER.stage_run("with_c", "d", a, lambda *x: None)
    same = ER.shipped_sentence({"molecules": 10, "places_differing": {"x_nolib": 0, "x_twins": 0}, "committed_default_has_glacier_term": True})
    differ = ER.shipped_sentence({"molecules": 10, "places_differing": {"x_nolib": 3, "x_twins": 0}, "committed_default_has_glacier_term": True})
    odd = ER.shipped_sentence({"molecules": 10, "places_differing": {"x_nolib": 3, "x_twins": 0}, "committed_default_has_glacier_term": False})
    assert "reproduces" in same and "reproduces" not in differ and "expected to differ" in differ and "find out why" in odd


def test_the_readings_rerun_nothing_whose_record_is_another_run_s(tiny_chain, tiny_reference, tmp_path, monkeypatch):
    """pipeline_readings.py reads an output already there only when its record names the settings and inputs this run
    would use; otherwise it stops and names what differs (the weights, the hide file, the library, GLACIER's term, the
    isomer stage's cut), and runs nothing."""
    import shutil

    from pipeline.formula_to_isomer import posterior as post
    from pipeline.results.evaluation.scripts import pipeline_readings as PR
    d, spectra, _ = tiny_chain
    out = tmp_path / "ds" / "view"
    out.mkdir(parents=True)
    shutil.copytree(d / "run" / "formula_to_isomer", out / "formula_to_isomer")
    kw = {"log": lambda *a: None, "spectra": d / "run" / "spectra", "reference": tiny_reference[0]}
    hide = tmp_path / "hide.parquet"
    pq.write_table(pa.table({"molecule_id": ["m1"], "observation_key": ["nothing"]}), hide)
    PR.rank(out, "formula_only_nolib", "formula-only", None, 1, library=False, **kw)
    PR.rank(out, "formula_only_twins", "formula-only", hide, 1, **kw)
    before = (out / "isomer_rank_formula_only_nolib" / "ranked.parquet").stat().st_mtime_ns
    assert PR.rank(out, "formula_only_nolib", "formula-only", None, 1, library=False, **kw) == 0.0  # there and the same: read
    assert PR.rank(out, "formula_only_twins", "formula-only", hide, 1, **kw) == 0.0
    assert (out / "isomer_rank_formula_only_nolib" / "ranked.parquet").stat().st_mtime_ns == before
    monkeypatch.setattr(W, "COMBINER", {**W.COMBINER, "formula-only": {**W.COMBINER["formula-only"], "a": W.COMBINER["formula-only"]["a"] + 1.0}})
    with pytest.raises(SystemExit, match=r"(?s)isomer_rank_formula_only_nolib is there but was made with other settings.*weights"):
        PR.rank(out, "formula_only_nolib", "formula-only", None, 1, library=False, **kw)
    monkeypatch.undo()
    pq.write_table(pa.table({"molecule_id": ["m1", "m2"], "observation_key": ["nothing", "else"]}), hide)
    with pytest.raises(SystemExit, match="hide sha256"):
        PR.rank(out, "formula_only_twins", "formula-only", hide, 1, **kw)
    with pytest.raises(SystemExit, match="reference files"):  # the library on where the run had it off
        PR.rank(out, "formula_only_nolib", "formula-only", None, 1, library=True, **kw)
    rec = json.loads((out / "isomer_rank_formula_only_nolib" / "record.json").read_text())
    rec["config"]["simulated"] = {"c": 1.0, "top": 100, "glacier_sha256": "x", "adduct": "[M+H]+", "energy_ev": 35.0, "instrument": "QTOF"}
    expected = PR.stage_expected(out, "formula-only", None, d / "run" / "spectra", tiny_reference[0], False)
    assert [x.split(":")[0] for x in PR.differences(expected, PR.rank_recorded(rec))] == ["GLACIER's term"]
    rec = json.loads((out / "isomer_rank_formula_only_nolib" / "record.json").read_text())
    rec["config"]["configuration"]["centring"] = "equal"  # another centring of the fragment terms
    assert [x.split(":")[0] for x in PR.differences(expected, PR.rank_recorded(rec))] == ["centring"]
    a_set = PR.stage_expected(out, "ranker-fragments-analogues", None, d / "run" / "spectra", tiny_reference[0], False)
    assert a_set["centring"] == "probability"  # what a record written before the centring was named reads as, when it computed the terms
    old = {"config": {"tier": 3, "keep": 100}, "input": {}}
    assert PR.rank_recorded(old)["centring"] == "probability"
    # the isomer stage: read when its index, cut and scores are this run's; refused when the cut differs
    assert PR.stages(None, out, 1, log=lambda *a: None, index=d / "index", base=d / "run") == {}
    monkeypatch.setattr(post, "MIN_SHARE", post.MIN_SHARE * 2)
    with pytest.raises(SystemExit, match="least share"):
        PR.stages(None, out, 1, log=lambda *a: None, index=d / "index", base=d / "run")


def test_the_summary_refuses_runs_of_two_pipelines_and_a_missing_dataset(tmp_path):
    """pipeline_summary.py reads every dataset's and view's records and stops when two name different weights or GLACIER
    settings, or when a dataset of the three-spectrum view has no reading."""
    from pipeline.results.evaluation.scripts import pipeline_summary as PS

    def write(ds, view, a, sim):
        d = tmp_path / ds / view
        for name, cfg in (("formula_to_isomer", {"version": {"stage": "2"}, "config": {"rule": "share", "top": 100, "min_share": 1.4e-5}, "git_commit": ds}),
                          (f"isomer_rank_{PS.F}_nolib", {"config": {"weights": {"a": 1.0, "lambda": 0.1}}}),
                          (f"isomer_rank_{PS.G}_nolib", {"config": {"weights": {"a": a, "lambda": 0.1, "b": 2.0}, "simulated": sim}})):
            (d / name).mkdir(parents=True, exist_ok=True)
            (d / name / "record.json").write_text(json.dumps(cfg))
    sim = {"c": 17.767, "top": 100, "adduct": "[M+H]+", "energy_ev": 35.0}
    for ds in PS.DATASETS:
        write(ds, PS.VIEWS[0], 2.0, sim)
    got = PS.pipeline_read(tmp_path)
    assert got["weights"][PS.G]["a"] == 2.0 and got["simulated"]["c"] == 17.767  # the commits differ by dataset: allowed
    write(PS.DATASETS[-1], PS.VIEWS[1], 2.0, None)
    with pytest.raises(SystemExit, match="another pipeline"):
        PS.pipeline_read(tmp_path)
    with pytest.raises(SystemExit, match="no up_to_3_spectra reading of"):
        PS.load(tmp_path)


@pytest.mark.parametrize("schema", ["v1", "v2_evidence", "v2_simulated", "v3"])
def test_read_ranked_reads_the_outputs_written_before_ranked_v4(schema, tmp_path):
    """read_ranked reads a ranked/v1, both ranked/v2 and a ranked/v3 file (ranked/v4 changed the record, not the table):
    today's schema, the columns they lack null, the others as written."""
    sch = {"v1": IR.RANKED_SCHEMA_V1, "v2_evidence": IR.RANKED_SCHEMA_V2_EVIDENCE, "v2_simulated": IR.RANKED_SCHEMA_V2_SIMULATED, "v3": IR.RANKED_SCHEMA}[schema]
    values = {"molecule_id": ["m1", "m1", "m2"], "rank": [1, 2, 1], "key": ["K1", "K2", "K1"], "smiles": ["C", "CC", "C"], "formula_key": [7, 7, 9],
              "formula_rank": [1, 1, 2], "score": [1.0, 0.5, 0.2], "prior": [0.1, 0.1, 0.0], "formula": [0.9, 0.4, 0.2], "spectral": [None, None, None],
              "fragment": [0.0, 0.1, 0.0], "analogue": [0.0, -0.1, 0.0], "library_cosine": [0.8, None, None], "library_spectra": [1, 0, 0],
              "promoted": [True, False, False], "source": ["index"] * 3, "simulated": [0.3, None, 0.1]}
    t = pa.table({f.name: pa.array(values[f.name], f.type) for f in sch}, schema=sch)
    pq.write_table(t, tmp_path / "ranked.parquet")
    (tmp_path / "record.json").write_text(json.dumps({"contract": f"ranked/{schema[:2]}"}))
    r = IR.read_ranked(tmp_path)
    assert r.schema == IR.RANKED_SCHEMA and r.num_rows == 3
    for f in IR.RANKED_SCHEMA:
        if f.name in sch.names:
            assert r.column(f.name).to_pylist() == t.column(f.name).to_pylist()
        else:
            assert r.column(f.name).null_count == 3
    assert IR.read_ranked(tmp_path, ["molecule_id", "rank"]).column_names == ["molecule_id", "rank"]


@pytest.mark.slow
@needs_checkpoint
def test_glacier_s_term_in_the_stage(tiny_chain, tiny_reference, ranker, monkeypatch, tmp_path):
    """The ranker with GLACIER's term read from a store: each molecule's first `shortlist` candidates by the ranker's
    score get c times the archive's cosine with their simulation (an empty one scores 0), the score holds the term, the
    order is by the new score (ties by the formula's rank, then the candidates' order), the library rule is unchanged,
    and with c = 0 the term is not computed and the order is the ranker's."""
    from pipeline.isomer_rank import simulated as SIM
    d, spectra, _ = tiny_chain
    cand = d / "run" / "formula_to_isomer"
    w1 = ranker_weights(tmp_path)
    c = pd.read_parquet(cand / "candidates.parquet", columns=["molecule_id", "smiles"])
    sp = pd.read_parquet(spectra)
    m1 = sp[sp.molecule_id == "m1"].iloc[0]
    glacier_setting(monkeypatch, shortlist=2)
    kw = dict(ranker=ranker, processes=1, **QUIET)
    base = IR.run(cand, spectra, tmp_path / "base", tiny_reference[0], weights=w1, **kw)
    b = pd.read_parquet(tmp_path / "base" / "ranked.parquet")
    bb = b.sort_values(["molecule_id", "score", "formula_rank"], ascending=[True, False, True], kind="stable")
    second = bb[bb.molecule_id == "m1"].smiles.iloc[1]  # m1's second by the ranker's score: within the term's two
    rng = np.random.default_rng(0)
    sims = {s: (np.sort(rng.uniform(20, 60, 5)), rng.uniform(0.1, 1, 5)) for s in sorted(set(c.smiles))}
    sims[second] = (np.asarray(m1.ms2_mzs, float), np.asarray(m1.ms2_normalized_intensities, float))  # m1's own spectrum: cosine 1
    empty = bb[bb.molecule_id == "m2"].smiles.iloc[0]
    sims[empty] = (np.zeros(0), np.zeros(0))  # a structure GLACIER could not simulate
    store = write_store(tmp_path / "store", sims)
    rec = IR.run(cand, spectra, tmp_path / "g", tiny_reference[0], weights=glacier_file(tmp_path, 5.0), simulations=[store], **kw)
    r = pd.read_parquet(tmp_path / "g" / "ranked.parquet")
    g = rec["config"]["simulated"]
    assert base["config"]["simulated"] is None and b.simulated.isna().all()
    assert g["c"] == "per molecule" and g["from_the_stores"] == g["structures"] and g["glacier"] is None and g["simulation"]["simulated_here"] == 0
    assert np.allclose(r.score, r.prior + r.formula + r.spectral + r.simulated.fillna(0.0))
    # the term's rows: each molecule's first two by the ranker's score (library hits not set first)
    want = set(zip(bb.groupby("molecule_id").head(2).molecule_id, bb.groupby("molecule_id").head(2).key))
    assert set(zip(r[r.simulated.notna()].molecule_id, r[r.simulated.notna()].key)) == want
    # the value: c times the mean over the molecule's comparable spectra of the archive's cosine
    qs, _ = SIM.query_spectra(spectra, sorted(pd.read_parquet(cand / "molecules.parquet").molecule_id))
    ids = sorted(pd.read_parquet(cand / "molecules.parquet").molecule_id)
    for row in r[r.simulated.notna()].itertuples():
        assert row.simulated == pytest.approx(5.0 * SIM.candidate_cosine(qs[ids.index(row.molecule_id)], *sims[row.smiles]))
    m1r = r[r.molecule_id == "m1"].set_index("smiles")
    assert m1r.loc[second, "simulated"] == pytest.approx(5.0) and r[r.smiles == empty].simulated.iloc[0] == 0.0
    assert r.simulated.notna().sum() == len(want) and g["empty_simulations"] == 1
    # the order: library hits first as before, then the new score, ties by the formula's rank
    assert r[r.promoted].key.tolist() == b[b.promoted].key.tolist() and r.groupby("molecule_id").promoted.apply(lambda x: x.iloc[: x.sum()].all()).all()
    for _, x in r[~r.promoted].groupby("molecule_id"):
        assert list(zip(-x.score, x.formula_rank)) == sorted(zip(-x.score, x.formula_rank))
    # c = 0: GLACIER's term not computed, the ranker's order and score
    zero = IR.run(cand, spectra, tmp_path / "zero", tiny_reference[0], weights=glacier_file(tmp_path, 0.0), simulations=[store], **kw)
    z = pd.read_parquet(tmp_path / "zero" / "ranked.parquet")
    assert zero["config"]["simulated"] is None and "glacier" not in zero["config"]["configuration"]["scorers"]
    pd.testing.assert_frame_equal(z, b)


def fake_simulate(calls: list, raises: frozenset = frozenset()):
    """A stand-in for simulated._simulate: a deterministic spectrum per SMILES (empty for "C"), counting the calls."""
    def simulate(chunk):
        rows = []
        for smiles in chunk:
            calls.append(smiles)
            if smiles in raises:
                rows.append((smiles, None, np.zeros(0), np.zeros(0), 0, "RuntimeError: no"))
                continue
            rng = np.random.default_rng(sum(map(ord, smiles)))
            mz = np.zeros(0) if smiles == "C" else np.sort(rng.uniform(20, 60, 4))
            rows.append((smiles, f"g:{smiles}", mz, rng.uniform(0.1, 1, len(mz)), len(mz), ""))
        return rows
    return simulate


def test_the_simulation_defaults_follow_the_box(monkeypatch, tmp_path):
    """This box (build/glacier/ there): the stores that exist and the cache; PIPELINE_SIMULATION_CACHE names another;
    PIPELINE_LOCAL_SIMULATIONS=off (the tests' own setting) reads and writes neither; elsewhere (Kaggle) neither."""
    from pipeline.isomer_rank import simulated as SIM
    (tmp_path / "build" / "glacier" / "simulations" / "MH_35eV").mkdir(parents=True)
    stores = (tmp_path / "build" / "glacier" / "simulations" / "MH_35eV", tmp_path / "build" / "absent")
    monkeypatch.setattr(SIM, "BUILD", tmp_path / "build")
    monkeypatch.setattr(SIM, "STORES", stores)
    monkeypatch.setattr(SIM, "CACHE", tmp_path / "build" / "glacier" / "cache" / "MH_35eV")
    assert SIM.default_cache() is None and SIM.default_stores() == []  # the tests' setting
    monkeypatch.delenv(SIM.ENV_LOCAL)
    assert SIM.default_cache() == SIM.CACHE and SIM.default_stores() == [stores[0]]
    monkeypatch.setenv(SIM.ENV_CACHE, str(tmp_path / "elsewhere"))
    assert SIM.default_cache() == tmp_path / "elsewhere"
    monkeypatch.delenv(SIM.ENV_CACHE)
    monkeypatch.setattr(SIM, "BUILD", tmp_path / "kaggle" / "build")  # no build/glacier/
    assert SIM.default_cache() is None


def test_appended_simulations_are_found_and_a_raised_one_is_not_kept(tmp_path):
    from pipeline.isomer_rank import simulated as SIM
    rows = fake_simulate([], frozenset({"CCN"}))(["CCO", "C", "CCN"])
    part = SIM.append_to_store(tmp_path / "cache", rows, {"CCO": "K1"}, "abc")
    part2 = SIM.append_to_store(tmp_path / "cache", fake_simulate([])(["CCCO"]), None, "abc")
    assert part.name != part2.name and part.name.startswith("part-") and not list((tmp_path / "cache").glob("*.tmp"))
    assert SIM.append_to_store(tmp_path / "cache", fake_simulate([], frozenset({"X"}))(["X"])) is None  # only a raised one: nothing written
    t = pq.read_table(part)
    assert t.column_names == ["molecule_key", "smiles", "glacier_smiles", "adduct", "energy", "instrument", "mz", "intensity", "peaks_merged", "error"]
    assert t.column("smiles").to_pylist() == ["CCO", "C"] and t.column("molecule_key").to_pylist() == ["K1", None]
    assert t.schema.metadata[b"glacier_sha256"] == b"abc" and set(t.column("adduct").to_pylist()) == {"[M+H]+"}
    held = SIM.store_lookup([tmp_path / "cache"], {"CCO", "C", "CCN", "CCCO"})
    assert set(held) == {"CCO", "C", "CCCO"} and len(held["C"][0]) == 0  # an empty simulation is kept, so it is not tried again
    assert np.array_equal(held["CCO"][0], rows[0][2]) and np.array_equal(held["CCO"][1], rows[0][3])
    log = [json.loads(x) for x in (tmp_path / "cache" / "writes.jsonl").read_text().splitlines()]
    assert [x["rows"] for x in log] == [2, 1] and log[0]["shard"] == part.name


def test_simulate_missing_appends_to_the_cache(monkeypatch, tmp_path):
    from pipeline.isomer_rank import simulated as SIM
    calls = []
    monkeypatch.setattr(SIM, "_init", lambda *a: None)
    monkeypatch.setattr(SIM, "_simulate", fake_simulate(calls, frozenset({"CCN"})))
    ckpt = tmp_path / "glacier.ckpt"
    ckpt.write_bytes(b"weights")
    made, counts = SIM.simulate_missing(["CCO", "C", "CCN"], ckpt, None, processes=1, log=lambda *a: None, cache=tmp_path / "cache", keys={"C": "K0"},
                                        max_raised_share=0.5)  # one of three raising: within this limit, not within the shipped one
    assert sorted(made) == ["C", "CCN", "CCO"] and counts["simulated_here"] == 3 and counts["raised"] == 1 and counts["cached"] == 2
    assert counts["first_error"] == "CCN: RuntimeError: no"
    t = pq.read_table(next((tmp_path / "cache").glob("part-*.parquet")))
    assert t.schema.metadata[b"glacier_sha256"].decode() == bulk_sha(ckpt) and sorted(t.column("smiles").to_pylist()) == ["C", "CCO"]
    _, counts = SIM.simulate_missing(["CCCO"], ckpt, None, processes=1, log=lambda *a: None)  # no cache: nothing written
    assert counts["cached"] == 0 and len(list((tmp_path / "cache").glob("part-*.parquet"))) == 1


def test_the_run_stops_when_glacier_s_simulations_raise(monkeypatch, tmp_path):
    """A stub GLACIER that raises: when every simulation of the run raises, or more than MAX_RAISED_SHARE of them, the
    run stops with the count and the first error's text, after the others are cached; a few raising within the limit
    score 0 and are counted, with the first error, and the run goes on."""
    from pipeline.isomer_rank import simulated as SIM
    monkeypatch.setattr(SIM, "_init", lambda *a: None)
    ckpt = tmp_path / "glacier.ckpt"
    ckpt.write_bytes(b"weights")
    quiet = {"processes": 1, "log": lambda *a: None}
    every = [f"C{'C' * i}O" for i in range(5)]
    monkeypatch.setattr(SIM, "_simulate", fake_simulate([], frozenset(every)))
    with pytest.raises(RuntimeError, match=r"5 of the 5 simulations made in this run raised .*all of them.*The first error: CO: RuntimeError: no"):
        SIM.simulate_missing(every, ckpt, None, **quiet)
    many = [f"N{'C' * i}" for i in range(200)]
    monkeypatch.setattr(SIM, "_simulate", fake_simulate([], frozenset(many[:3])))  # 1.5 %: above the 1 % limit
    with pytest.raises(RuntimeError, match=r"3 of the 200 simulations made in this run raised \(1\.50%; the limit is 1%\)"):
        SIM.simulate_missing(many, ckpt, None, cache=tmp_path / "cache", **quiet)
    assert sorted(pq.read_table(next((tmp_path / "cache").glob("part-*.parquet"))).column("smiles").to_pylist()) == sorted(many[3:])  # cached before the stop
    monkeypatch.setattr(SIM, "_simulate", fake_simulate([], frozenset(many[:2])))  # 1 %: at the limit, not above it
    made, counts = SIM.simulate_missing(many, ckpt, None, **quiet)
    assert len(made) == 200 and counts["raised"] == 2 and counts["first_error"] == "N: RuntimeError: no" and counts["max_raised_share"] == SIM.MAX_RAISED_SHARE
    assert len(made["N"][0]) == 0  # a raised one scores as an empty simulation
    monkeypatch.setattr(SIM, "_simulate", fake_simulate([]))
    assert SIM.simulate_missing(many[:4], ckpt, None, **quiet)[1]["first_error"] is None


def test_a_rerun_that_meets_a_structure_glacier_cannot_simulate_goes_on(tiny_chain, monkeypatch, tmp_path):
    """A structure whose simulation raises is not cached, so every later run simulates it again. The limit is a share of
    the structures GLACIER's term reads, the cache's included: the rerun that simulates only that structure goes on as
    the first run did (it scores 0), and a GLACIER that raises for every structure it must simulate stops when they are
    more than the limit's share of the term's structures, or all of them."""
    from pipeline.isomer_rank import scorers as SR
    from pipeline.isomer_rank import simulated as SIM
    d, spectra, _ = tiny_chain
    cand = d / "run" / "formula_to_isomer"
    t = pd.read_parquet(cand / "candidates.parquet", columns=["molecule_id", "smiles"])
    molecules = sorted(pd.read_parquet(cand / "molecules.parquet").molecule_id)
    mol = t.molecule_id.map({m: i for i, m in enumerate(molecules)}).to_numpy(np.int64)
    rows = np.arange(len(t))
    comparable, _ = SIM.query_spectra(spectra, molecules)
    need = sorted({s for s, m in zip(t.smiles, mol) if m in comparable})
    assert len(need) >= 3
    bad = need[0]
    monkeypatch.setattr(SIM, "_init", lambda *a: None)
    monkeypatch.setattr(SIM, "MAX_RAISED_SHARE", 1.5 / len(need))  # one of the term's structures raising is within the limit, two are not
    ckpt = tmp_path / "glacier.ckpt"
    ckpt.write_bytes(b"weights")
    cfg = {"glacier_sha256": None, "adduct": SIM.ADDUCT, "energy_ev": SIM.ENERGY, "instrument": SIM.INSTRUMENT}

    def run(cache):
        return SR.glacier_cosine(cfg, cand, spectra, molecules, mol, rows, rows, [], ckpt, 1, lambda *a: None, cache=cache)

    calls = []
    monkeypatch.setattr(SIM, "_simulate", fake_simulate(calls, frozenset({bad})))
    first, info = run(tmp_path / "cache")
    assert info["simulation"]["simulated_here"] == len(need) and info["simulation"]["raised"] == 1 and info["simulation"]["cached"] == len(need) - 1
    calls.clear()
    again, info = run(tmp_path / "cache")  # the cache holds every structure but the one that raised: only it is simulated, and it raises again
    assert calls == [bad] and info["simulation"]["raised"] == 1 and info["simulation"]["raised_share_of"] == info["structures"] == len(need)
    assert np.array_equal(first, again, equal_nan=True) and (again[(t.smiles == bad).to_numpy() & np.isin(mol, list(comparable))] == 0).all()
    SIM.append_to_store(tmp_path / "most", fake_simulate([])(need[2:]))  # a cache holding all but two of the term's structures
    monkeypatch.setattr(SIM, "_simulate", fake_simulate([], frozenset(need)))  # a GLACIER that raises for every structure
    with pytest.raises(RuntimeError, match=rf"2 of the {len(need)} structures GLACIER's term reads \(2 of them simulated in this run.*the limit is"):
        run(tmp_path / "most")
    with pytest.raises(RuntimeError, match=rf"{len(need)} of the {len(need)} simulations made in this run raised .*all of them"):
        run(None)


def test_a_cache_that_cannot_be_written_does_not_fail_the_run(monkeypatch, tmp_path):
    from pipeline.isomer_rank import simulated as SIM
    monkeypatch.setattr(SIM, "_init", lambda *a: None)
    monkeypatch.setattr(SIM, "_simulate", fake_simulate([]))
    ckpt = tmp_path / "glacier.ckpt"
    ckpt.write_bytes(b"weights")
    afile = tmp_path / "afile"
    afile.write_text("not a directory")
    made, counts = SIM.simulate_missing(["CCO"], ckpt, None, processes=1, log=lambda *a: None, cache=afile)
    assert "CCO" in made and counts["cached"] == 0 and "cache_error" in counts
    assert SIM.usable_cache(afile, log=lambda *a: None) is None and SIM.usable_cache(None) is None
    ro = tmp_path / "readonly"
    ro.mkdir()
    ro.chmod(0o555)
    try:
        assert os.access(ro, os.W_OK) or SIM.usable_cache(ro, log=lambda *a: None) is None  # (root can write anywhere)
    finally:
        ro.chmod(0o755)
    assert SIM.usable_cache(tmp_path / "new" / "cache", log=lambda *a: None) == tmp_path / "new" / "cache" and (tmp_path / "new" / "cache").is_dir()


def test_a_store_or_shard_of_another_setting_is_not_read(tmp_path):
    """A cache shard made with another GLACIER checkpoint, or a store whose record.json names another checkpoint, adduct
    or energy, is skipped; a store without a record and a shard without metadata are read; a shard that cannot be read
    is skipped, and the log says so."""
    from pipeline.isomer_rank import simulated as SIM
    said = []
    SIM.append_to_store(tmp_path / "cache", fake_simulate([])(["CCO"]), None, "old")
    SIM.append_to_store(tmp_path / "cache", fake_simulate([])(["CCCO"]), None, "new")
    (tmp_path / "cache" / "part-zz-broken.parquet").write_bytes(b"half a file")
    held = SIM.store_lookup([tmp_path / "cache"], {"CCO", "CCCO"}, glacier_sha256="new", log=said.append)
    assert set(held) == {"CCCO"} and any("another setting" in x for x in said) and any("cannot be read" in x for x in said)
    assert set(SIM.store_lookup([tmp_path / "cache"], {"CCO", "CCCO"})) == {"CCO", "CCCO"}  # no checkpoint given: both read
    plain = write_store(tmp_path / "plain", {"CCN": (np.array([30.0]), np.array([1.0]))})
    assert set(SIM.store_lookup([plain], {"CCN"}, glacier_sha256="new")) == {"CCN"}
    for bad in ({"checkpoint_sha256": "old"}, {"adduct": "[M+Na]+"}, {"energy_ev": 20.0}):
        (plain / "record.json").write_text(json.dumps({"checkpoint_sha256": "new", "adduct": "[M+H]+", "energy_ev": 35.0, "instrument": "QTOF", **bad}))
        assert SIM.store_lookup([plain], {"CCN"}, glacier_sha256="new") == {}
    (plain / "record.json").write_text(json.dumps({"checkpoint_sha256": "new", "adduct": "[M+H]+", "energy_ev": 35.0, "instrument": "QTOF"}))
    assert set(SIM.store_lookup([plain], {"CCN"}, glacier_sha256="new")) == {"CCN"}
    md = pq.read_schema(next((tmp_path / "cache").glob("part-c*.parquet"))).metadata
    assert md[b"adduct"] == b"[M+H]+" and md[b"energy"] == b"35.0" and md[b"instrument"] == b"QTOF"


def bulk_sha(path) -> str:
    from pipeline.glacier import bulk
    return bulk.sha256(path)


@pytest.mark.slow
@needs_checkpoint
def test_the_stage_simulates_a_structure_once(tiny_chain, tiny_reference, ranker, monkeypatch, tmp_path):
    """With a cache, the first run simulates what no store holds and appends it; the next run reads it all from the
    cache, simulates nothing and writes the same ranking. Without one (False) nothing is written."""
    from pipeline.isomer_rank import simulated as SIM
    d, spectra, _ = tiny_chain
    cand = d / "run" / "formula_to_isomer"
    calls = []
    monkeypatch.setattr(SIM, "_init", lambda *a: None)
    monkeypatch.setattr(SIM, "_simulate", fake_simulate(calls))
    glacier_setting(monkeypatch, shortlist=2, glacier_sha256=None)
    ckpt = tmp_path / "glacier.ckpt"
    ckpt.write_bytes(b"weights")
    kw = dict(weights=glacier_file(tmp_path, 5.0), ranker=ranker, processes=1, glacier=ckpt, **QUIET)
    cache = tmp_path / "cache"
    first = IR.run(cand, spectra, tmp_path / "a", tiny_reference[0], simulations=[], simulation_cache=cache, **kw)["config"]["simulated"]
    n = first["structures"]
    assert n > 0 and first["from_the_stores"] == 0 and first["simulation"]["simulated_here"] == n == len(calls) and first["simulation"]["cached"] == n
    assert first["cache"] == str(cache)
    second = IR.run(cand, spectra, tmp_path / "b", tiny_reference[0], simulations=[], simulation_cache=cache, **kw)["config"]["simulated"]
    assert second["from_the_stores"] == n and second["simulation"]["simulated_here"] == 0 and len(calls) == n
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "a" / "ranked.parquet"), pd.read_parquet(tmp_path / "b" / "ranked.parquet"))
    keys = set(pq.read_table(next(cache.glob("part-*.parquet"))).column("molecule_key").to_pylist())
    assert None not in keys and keys <= set(pd.read_parquet(cand / "candidates.parquet").key)
    off = IR.run(cand, spectra, tmp_path / "c", tiny_reference[0], simulations=[], simulation_cache=False, **kw)["config"]["simulated"]
    assert off["cache"] is None and off["simulation"]["simulated_here"] == n and len(list(cache.glob("part-*.parquet"))) == 1
    afile = tmp_path / "afile"
    afile.write_text("not a directory")
    bad = IR.run(cand, spectra, tmp_path / "d", tiny_reference[0], simulations=[], simulation_cache=afile, **kw)["config"]["simulated"]
    assert bad["simulation"]["simulated_here"] == n and bad["simulation"]["cached"] == 0 and afile.read_text() == "not a directory"


GLACIER_STORE = INPUTS / "glacier" / "simulations" / "MH_35eV"


@pytest.mark.slow
@pytest.mark.skipif(not GLACIER_CKPT.exists() or not GLACIER_STORE.exists(), reason="GLACIER's checkpoint or store is not here (pipeline/glacier/bulk.py)")
def test_a_simulation_made_by_the_stage_is_the_store_s():
    """simulated.simulate_missing in this process (the Kaggle notebook's layout: one process of 4 torch threads) gives
    the store's simulations bit for bit (the store: bulk.py, 8 processes of 4 threads)."""
    from pipeline.glacier import CHECKPOINT_SHA256
    from pipeline.isomer_rank import simulated as SIM
    t = pq.read_table(sorted(GLACIER_STORE.glob("part-*.parquet"))[0], columns=["smiles", "mz", "intensity"]).slice(0, 3).to_pylist()
    made, counts = SIM.simulate_missing([x["smiles"] for x in t], GLACIER_CKPT, CHECKPOINT_SHA256, processes=1, log=lambda *a: None)
    assert counts["simulated_here"] == 3 and counts["raised"] == 0
    for x in t:
        assert np.array_equal(made[x["smiles"]][0], np.asarray(x["mz"])) and np.array_equal(made[x["smiles"]][1], np.asarray(x["intensity"]))
    held = SIM.store_lookup([GLACIER_STORE], {x["smiles"] for x in t})
    assert all(np.array_equal(held[x["smiles"]][1], np.asarray(x["intensity"])) for x in t)
    with pytest.raises(ValueError, match="SHA-256"):
        SIM.simulate_missing(["CCO"], GLACIER_CKPT, "0" * 64, log=lambda *a: None)


def test_a_variant_gives_the_code_ranker_and_notebook_names_of_their_own(monkeypatch):
    """kaggle_upload --variant: the code and ranker datasets and the notebook get `-<variant>`; the index and the
    reference spectra stay shared; a name Kaggle would not take is refused."""
    from pipeline.deploy import kaggle_upload as KU
    monkeypatch.setattr(KU, "DATASETS", dict(KU.DATASETS))
    monkeypatch.setattr(KU, "NOTEBOOK_SLUG", KU.NOTEBOOK_SLUG)
    KU.use_variant("glacier")
    assert KU.DATASETS == {"index": "mass-spec-isomer-index", "reference": "mass-spec-reference-spectra", "code": "mass-spec-pipeline-code-glacier",
                           "ranker": "mass-spec-ranker-glacier", "analogue": "mass-spec-analogue-structures",
                           "embedding": "mass-spec-embedding-library", "obtainable": "mass-spec-coconut-obtainable"}  # the analogue structures, the embeddings file and npobt's table stay shared
    assert KU.NOTEBOOK_SLUG == "mass-spec-pipeline-submit-glacier"
    with pytest.raises(SystemExit, match="lower-case"):
        KU.use_variant("Bad_Name")


# ------------------------------------------------------------- the class share and "annotated first" (17 November 2026)

def test_annotated_first_orders_the_classes_and_is_the_limit_of_a_share_of_0():
    """score.order with `first` (the annotated rows): after the library hits every annotated row of a molecule before
    every PubChem-only one, each class by the score, ties as before, within each molecule; the shortlist the same way;
    the class term at a tiny share gives that order (the limit), while a share of 0 loses the PubChem-only rows' order
    (every one at minus infinity: why the stage refuses it); combiner.order passes it on."""
    from pipeline.isomer_rank import combiner as CB
    from pipeline.isomer_rank import shortlist as SL
    mol = np.zeros(6, int)
    ann = np.array([False, True, False, True, False, True])
    s = np.array([3.0, 1.0, 4.0, 2.0, 5.0, 0.5])
    fr = np.ones(6, int)
    assert SC.order(mol, s, fr, first=ann)[0].tolist() == [3, 1, 5, 4, 2, 0]
    lib = np.array([np.nan, np.nan, 0.9, np.nan, np.nan, np.nan])
    assert SC.order(mol, s, fr, lib, first=ann)[0].tolist() == [2, 3, 1, 5, 4, 0]  # the library hit first, whatever its class
    at = lambda q: SC.order(mol, s + SC.class_term(ann, mol, q), fr)[0].tolist()  # noqa: E731
    assert at(1e-300) == SC.order(mol, s + SC.class_term(ann, mol, 1 / 3), fr, first=ann)[0].tolist() == [3, 1, 5, 4, 2, 0]
    assert at(0.0) == [3, 1, 5, 0, 2, 4]  # at 0 the PubChem-only rows tie and fall to the candidates' order
    assert at(1 / 3) != at(1e-300)
    assert SL.rows(mol, s, fr, 2, first=ann).tolist() == [1, 3] and SL.rows(mol, s, fr, 2).tolist() == [2, 4]
    two = np.array([0, 0, 0, 1, 1, 1])
    assert SC.order(two, s, fr, first=ann)[0].tolist() == [1, 2, 0, 3, 5, 4]
    short = np.array([True, True, False, False, True, False])
    assert SC.order(mol, s, fr, shortlisted=short, first=ann)[0].tolist() == [1, 4, 0, 3, 5, 2]  # shortlisted first, then the class, then the score
    cfg = CB.configure("formula-only", ["m1"], 1 / 3, **QUIET)
    assert CB.order(cfg, mol, s, fr, None, SC.CUTOFF, first=ann)[0].tolist() == [3, 1, 5, 4, 2, 0]
    assert CB.order(cfg, mol, s, fr, None, SC.CUTOFF)[0].tolist() == SC.order(mol, s, fr)[0].tolist()


@pytest.mark.slow
@needs_checkpoint
def test_annotated_first_in_the_stage_is_the_limit_of_a_share_of_0(tiny_chain, tiny_reference, ranker, monkeypatch, tmp_path):
    """stage.run(annotated_first=True) with the set ranker-glacier-fragments-analogues (GLACIER's term and the fragment, loss and analogue terms,
    the equal centring), its shortlist cut to 3 so that the class order picks it: every annotated candidate of a
    molecule before its PubChem-only ones, and the same candidates, order and terms as a run at a share of 1e-300; the
    record says so; a share of 0 or 1, and a set with the probability centring, are refused."""
    from pipeline.isomer_rank import analogue as A
    d, spectra, _ = tiny_chain
    cand = d / "run" / "formula_to_isomer"
    ref_dir = tiny_reference[0]
    structures = tmp_path / "structures.parquet"
    A.build_structures(ref_dir.parent / "table.parquet", ref_dir, structures, processes=1, log=lambda *a: None)
    rng = np.random.default_rng(5)
    smiles = sorted(set(pd.read_parquet(cand / "candidates.parquet").smiles))
    store = write_store(tmp_path / "store", {s: (np.sort(rng.uniform(20, 60, 5)), rng.uniform(0.1, 1, 5)) for s in smiles})
    name = FIT.GLACIER_FRAGMENTS_SET
    assert W.COMBINER[name]["centring"] == "equal"
    monkeypatch.setitem(W.COMBINER, name, {**W.COMBINER[name], "shortlist": 3})
    kw = dict(weights=name, ranker=ranker, processes=1, simulations=[store], simulation_cache=False, analogue_reference=ref_dir, structures=structures, **QUIET)
    first = IR.run(cand, spectra, tmp_path / "first", None, annotated_first=True, **kw)
    limit = IR.run(cand, spectra, tmp_path / "limit", None, q=1e-300, **kw)
    IR.run(cand, spectra, tmp_path / "first_high", None, q=0.999, annotated_first=True, **kw)
    high = IR.run(cand, spectra, tmp_path / "high", None, q=0.999, **kw)
    a, b, h1, c = (pd.read_parquet(tmp_path / x / "ranked.parquet") for x in ("first", "limit", "first_high", "high"))
    cols = ["molecule_id", "rank", "key", "formula", "spectral", "simulated", "fragment", "analogue"]
    pd.testing.assert_frame_equal(a[cols], b[cols])  # the limit of a share of 0
    pd.testing.assert_frame_equal(a[cols], h1[cols])  # and whatever the share it is run at: within a class the class term is one constant
    assert first["config"]["annotated_first"] is True and first["config"]["q"] == SC.Q and first["config"]["class_order"] == SC.ANNOTATED_FIRST_RULE
    assert limit["config"]["annotated_first"] is False and high["config"]["annotated_first"] is False and high["config"]["q"] == 0.999
    flags = pd.read_parquet(cand / "candidates.parquet", columns=["molecule_id", "key", *SC.ANNOTATION_FLAGS]).drop_duplicates(["molecule_id", "key"])
    flags["ann"] = SC.annotated({f: flags[f].to_numpy() for f in SC.ANNOTATION_FLAGS})
    classes = lambda r: r.merge(flags[["molecule_id", "key", "ann"]], on=["molecule_id", "key"]).groupby("molecule_id", sort=False).ann.agg(list)  # noqa: E731
    assert all(x == sorted(x, reverse=True) for x in classes(a))  # within each molecule: annotated, then PubChem-only
    assert any(x != sorted(x, reverse=True) for x in classes(c))  # not so at a share of 0.999: the check can tell
    assert (a.simulated.notna().groupby(a.molecule_id).sum() <= 3).all()
    with pytest.raises(ValueError, match=r"strictly between 0 and 1.*--annotated-first"):
        IR.run(cand, spectra, tmp_path / "zero", None, q=0.0, **kw)
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        IR.run(cand, spectra, tmp_path / "one", None, q=1.0, **kw)
    with pytest.raises(ValueError, match="probability centring"):
        IR.run(cand, spectra, tmp_path / "prob", None, annotated_first=True, **{**kw, "weights": "ranker-fragments-analogues"})


def test_the_share_reaches_the_stage_from_the_submission_and_the_runner(tiny_chain, tiny_reference, tmp_path):
    """submission.run and pipeline/run.py pass --q and --annotated-first to the ranking stage, off by default; the
    default writes what it wrote before (the shipped share, no class order)."""
    from pipeline import submission
    d, spectra, _ = tiny_chain
    kw = dict(index=d / "index", processes=1, reference=tiny_reference[0], weights="formula-only", **QUIET)
    got = {}
    for tag, extra in (("default", {}), ("q15", {"q": 0.15}), ("first", {"annotated_first": True})):
        csv = submission.run(spectra, tmp_path / tag, **kw, **extra)
        got[tag] = (csv.read_bytes(), json.loads((tmp_path / tag / "isomer_rank" / "record.json").read_text())["config"])
    assert (got["default"][1]["q"], got["default"][1]["annotated_first"]) == (SC.Q, False)
    assert (got["q15"][1]["q"], got["q15"][1]["annotated_first"]) == (0.15, False)
    assert (got["first"][1]["q"], got["first"][1]["annotated_first"]) == (SC.Q, True)
    P.run(spectra, tmp_path / "runner", index=d / "index", processes=1, spectra_state="raw", precision_decimals=submission.PRECISION_DECIMALS,
          reference=tiny_reference[0], weights="formula-only",
          annotated_first=True, **QUIET)
    rec = json.loads((tmp_path / "runner" / "isomer_rank" / "record.json").read_text())["config"]
    assert rec["annotated_first"] is True and (tmp_path / "runner" / "isomer_rank" / "ranked.parquet").read_bytes() == \
        (tmp_path / "first" / "isomer_rank" / "ranked.parquet").read_bytes()


def test_the_notebook_s_share_line_and_the_upload_s_option():
    """notebook.py's SHARE (None: the shipped share) as submission.run's options; kaggle_upload.py --share sets the line
    to a number strictly between 0 and 1 or "annotated-first", and refuses anything else before pushing."""
    sys.path.insert(0, str(ROOT / "pipeline" / "deploy"))
    import kaggle_upload as K
    nb = load_notebook()
    assert nb.SHARE is None and nb.share_options(None) == {}
    assert nb.share_options(0.15) == {"q": 0.15} and nb.share_options("annotated-first") == {"annotated_first": True}
    for bad in (0, 1, 1.5, -0.1, "0.15", "x", True):
        with pytest.raises(SystemExit):
            nb.share_options(bad)
    assert K.share_value(None) is None and K.share_value("0.05") == 0.05 and K.share_value("annotated-first") == "annotated-first"
    for bad in ("0", "1", "abc", "-0.2"):
        with pytest.raises(SystemExit):
            K.share_value(bad)
    assert "\nSHARE = None  #" in K.notebook_source(None)
    for value, line in ((K.share_value("0.15"), "\nSHARE = 0.15  # set by kaggle_upload.py notebook --share"),
                        (K.share_value("annotated-first"), "\nSHARE = 'annotated-first'  # set by kaggle_upload.py notebook --share")):
        src = K.notebook_source("ranker-glacier-fragments-analogues", None, value)
        assert line in src and "\nWEIGHTS = 'ranker-glacier-fragments-analogues'  # set by" in src and compile(src, "notebook", "exec")
        ns = {}
        exec(compile("\n".join(x for x in src.splitlines() if x.startswith(("SHARE =", "WEIGHTS ="))), "lines", "exec"), ns)
        assert nb.share_options(ns["SHARE"]) in ({"q": 0.15}, {"annotated_first": True})


def test_the_readings_name_and_find_a_treatment_of_the_class_share(tmp_path):
    """pipeline_readings.py --q and --annotated-first: the reading's name (`<set>__share_0p15`, `<set>__annotated_first`;
    none at the shipped share), the treatment runs found in a tree, and the share and class order compared with a
    run's record before it is read."""
    from pipeline.results.evaluation.scripts import pipeline_readings as PR
    assert PR.treatment(None, False) is None and PR.treatment(1 / 3, False) is None
    assert PR.treatment(0.15, False) == "share_0p15" and PR.treatment(0.05, False) == "share_0p05" and PR.treatment(None, True) == "annotated_first"
    for q, af in ((0.15, True), (0.0, False), (1.0, False)):
        with pytest.raises(SystemExit):
            PR.treatment(q, af)
    for name, done in (("ranker_glacier_fragments_analogues__share_0p15", True), ("ranker_glacier_fragments_analogues__annotated_first", True),
                       ("ranker_glacier_fragments_analogues__share_0p05", False), ("ranker_glacier_fragments_analogues", True)):
        (tmp_path / f"isomer_rank_{name}_nolib").mkdir()
        if done:
            (tmp_path / f"isomer_rank_{name}_nolib" / "record.json").write_text("{}")
    assert PR.treatments(tmp_path) == ["ranker_glacier_fragments_analogues__annotated_first", "ranker_glacier_fragments_analogues__share_0p15"]
    rec = {"config": {"weights_set": PR.DEFAULT_SET, "q": 0.15, "annotated_first": False, "keep": 100}, "input": {}}
    assert PR.rank_recorded(rec)["q"] == 0.15 and PR.rank_recorded(rec)["annotated first"] is False
    assert PR.rank_recorded({"config": {"q": SC.Q, "keep": 100}, "input": {}})["annotated first"] is False  # a record of before the option
    assert PR.rank_recorded({**rec, "config": {**rec["config"], "annotated_first": True}})["annotated first"] is True
    assert PR.DEFAULT_SET == W.DEFAULT == PR.WATER_FINAL30B_SET and PR.label(PR.DEFAULT_SET) == "ranker_mean_of_three_final30b_glacier_fragments_water_substructure_npshare_before_obtainable"
    assert PR.VENDOR_SET in PR.SETS and PR.label(PR.VENDOR_SET) == "ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable"  # the default until 21 November 2026
    assert PR.label(PR.GLACIER_ANALOGUES_SET) == "ranker_glacier_fragments_analogues" and PR.DEFAULT_SET in PR.SETS
