"""Track Y4 seed-edit generator (`pipeline/seed_edit_gen`): schema parity with Big 1C, formula and blindness rules,
lazy key filter, ens4 scale parity, leak-audit detection, and +0 lines in stage.py / config.py."""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
import random
import subprocess

import numpy as np
import pytest

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
BIG1C_SCHEMA = Path("/home/dean/mass-spec-4-045659-w16-big1c-c3-placer/pipeline/c3_placer/schema.py")
VENDORED_SHA256 = "069a1d761c229711c2d92ff97f7d855852cb08aafc8e15f0b4eed4a606b04add"
RESULTS = ROOT / "pipeline" / "results" / "w16b_y4_seed_edit_gen"


def _fk(formula: str) -> int:
    from pipeline.formula import rules as R
    return int(R.pack_keys(R.parse_formula(formula)[None, :])[0])


def _rdkit_fk(smi: str) -> int:
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    return _fk(CalcMolFormula(Chem.MolFromSmiles(smi)))


@pytest.fixture(scope="module")
def lib():
    from pipeline.seed_edit_gen import edits as E
    try:
        return E.load_mmp_library()
    except FileNotFoundError:
        pytest.skip("COCONUT MMP library not installed")


# ------------------------------------------------------------------------------------------------- schema parity
def test_vendored_placer_schema_is_byte_identical():
    body = (ROOT / "pipeline/seed_edit_gen/placer_schema.py").read_text(encoding="utf-8").split("\n", 1)[1]
    assert hashlib.sha256(body.encode("utf-8")).hexdigest() == VENDORED_SHA256
    if BIG1C_SCHEMA.is_file():
        assert body == BIG1C_SCHEMA.read_text(encoding="utf-8"), "Big 1C changed its schema: re-vendor and re-check"


def test_plugin_rows_load_through_placer_schema():
    from pipeline.seed_edit_gen import placer_schema as S
    from pipeline.seed_edit_gen import plugin as PL
    row = {"dataset": "d", "molecule_id": "m", "condition": "B_tier3b", "gen_rank": 3, "in_top12": True,
           "source": "editor", "rank_score": 1.0, "edit_kinds": 1, "key": "AAAAAAAAAAAAAA", "smiles": "CCO",
           "formula_key": _fk("C2H6O"), "ranker_z": 0.3, "formula_llr": -0.2, "min_parent_rank": 2, "n_routes": 3,
           "edit_hops": 1, "editor_n_parents": 2, "editor_beam_rank": 3.0, "seed_keys": "X,Y"}
    pr = PL.plugin_row(row)
    assert set(pr) == set(PL.PLACER_FIELDS) | {"source"}
    c = S.PluginCandidate.from_mapping(pr)
    assert c.source == PL.SOURCE == "editor" and c.source in S.PLUGIN_SOURCES
    assert set(c.scores) == set(PL.SCORE_FIELDS)
    known = set(S.SCORE_FEATURES) | set(S.PROVENANCE_FEATURES) | set(S.PLUGIN_FEATURES)
    assert set(PL.SCORE_FIELDS) <= known
    assert not set(PL.POOL_COLUMNS) & PL.FORBIDDEN_COLUMNS
    assert not (set(PL.POOL_COLUMNS) - set(PL.BOOKKEEPING)) & S.FORBIDDEN_INPUTS
    assert not set(pr) & S.FORBIDDEN_INPUTS


# ------------------------------------------------------------------------------------------------- seed edits
SEEDS = [("COc1cc(C=CC(=O)O)ccc1O", "C10H10O4"), ("CC(=O)Oc1ccccc1C(=O)O", "C9H8O4"),
         ("OC1C(O)C(OC2=CC=C(C=C2)C=O)OC(CO)C1O", "C13H16O7")]


@pytest.mark.parametrize("smi,formula", SEEDS)
def test_seed_edits_keep_the_formula_and_are_deterministic(lib, smi, formula):
    from rdkit import Chem
    from pipeline.seed_edit_gen import edits as E
    a = E.seed_edits(smi, _fk(formula), lib, with_c4=True)
    b = E.seed_edits(smi, _fk(formula), lib, with_c4=True)
    assert a.ok and a.products and a.products == b.products
    for p, bits in a.products.items():
        assert _rdkit_fk(p) == _fk(formula), p
        assert "." not in p and "@" not in p and "/" not in p and "\\" not in p
        assert Chem.MolToSmiles(Chem.MolFromSmiles(p)) == p
        assert bits and not bits & ~7
    c = E.seed_edits(smi, _fk(formula), lib, with_c4=False)
    assert all(not bits & E.KIND_BITS["C4"] for bits in c.products.values())


def test_seed_with_a_mismatched_catalogue_formula_gives_nothing(lib):
    from pipeline.seed_edit_gen import edits as E
    # a carbocation entry: preparing it adds a hydrogen, so its moves would land on another formula (Y3 audit fix)
    r = E.seed_edits("C[CH+]c1ccccc1", _fk("C8H9"), lib, with_c4=True)
    assert not r.ok and not r.products
    r = E.seed_edits("CCOc1ccccc1", _fk("C8H12O"), lib, with_c4=True)  # wrong catalogue formula
    assert not r.ok and not r.products


# ------------------------------------------------------------------------------------------------ generator rules
def _fake_edits(products_by_seed):
    from pipeline.seed_edit_gen import edits as E

    def edits_of(seed, with_c4):
        prods = products_by_seed.get(seed.smiles, {})
        return E.SeedEdits(seed.smiles, seed.formula_key, with_c4, True, dict(prods))
    return edits_of


def test_only_blind_formula_seeds_within_k_are_edited():
    from pipeline.seed_edit_gen import generator as GEN
    f1, f2 = _fk("C10H10O4"), _fk("C9H8O4")
    seeds = [GEN.Seed(1, "K1", "s1", f1), GEN.Seed(2, "K2", "s2", f2), GEN.Seed(3, "K3", "s3", f1),
             GEN.Seed(11, "K11", "s11", f1)]
    prods = {"s1": {"p1": 1}, "s2": {"p2": 1}, "s3": {"p3": 4}, "s11": {"p11": 1}}
    pool = GEN.assemble_pool(seeds, [f1], _fake_edits(prods), GEN.CONFIGS["C_K10"])
    assert set(pool) == {"p1", "p3"}  # s2 is off the blind formulas, s11 is below K = 10
    assert pool["p3"].hops == 2 and pool["p1"].hops == 1
    pool25 = GEN.assemble_pool(seeds, [f1], _fake_edits(prods), GEN.CONFIGS["C_K25"])
    assert set(pool25) == {"p1", "p3", "p11"}
    # C4 products of a seed below c4_top are not used
    seeds2 = [GEN.Seed(12, "K12", "s3", f1)]
    assert GEN.assemble_pool(seeds2, [f1], _fake_edits(prods), GEN.CONFIGS["C_K25"]) == {}


def test_generator_api_takes_no_label_or_condition():
    from pipeline.seed_edit_gen import generator as GEN
    from pipeline.seed_edit_gen import live as LIVE
    from pipeline.seed_edit_gen import parents as PA
    banned = ("answer", "truth", "condition", "label", "cluster", "stratum", "is_", "fold", "tanimoto")
    for fn in (GEN.assemble_pool, GEN.rank_and_filter, GEN.merge_blocal, GEN.cap_pool, GEN.cap_order, LIVE.generate,
               LIVE.finish, LIVE.run_one, PA.blocal_products):
        for name in inspect.signature(fn).parameters:
            assert not any(b in name.lower() for b in banned), f"{fn.__name__}({name})"


def test_pool_is_independent_of_seed_order_and_symmetric_across_conditions():
    """Condition-symmetry invariant: the pool is a pure function of (seeds, formulas, known keys). Two conditions
    with the same inputs get bit-identical rows; input order does not matter."""
    from pipeline.seed_edit_gen import generator as GEN
    f1 = _fk("C10H10O4")
    seeds = [GEN.Seed(i, f"K{i}", f"s{i}", f1) for i in range(1, 9)]
    prods = {f"s{i}": {f"p{j}": 1 + (j % 3 == 0) for j in range(i, i + 6)} for i in range(1, 9)}
    rz = {f"p{j}": float(np.sin(j)) for j in range(1, 20)}
    keyf = {f"p{j}": f"KEY{j % 11:02d}" for j in range(1, 20)}

    def run(order, known):
        pool = GEN.assemble_pool(order, [f1], _fake_edits(prods), GEN.CONFIGS["C_K10"])
        return GEN.rank_and_filter(pool, rz, {f1: 0.5}, {f1: known}, {s.key for s in order}, keyf.get, 2.0887,
                                   30.3994, top_n=25)[0]

    a = run(seeds, {"KEY03"})
    sh = list(seeds)
    random.Random(1).shuffle(sh)
    assert run(sh, {"KEY03"}) == a
    assert all(r["key"] != "KEY03" for r in a)


def test_rank_and_filter_drops_known_seed_banned_and_duplicate_keys():
    from pipeline.seed_edit_gen import generator as GEN
    f1 = _fk("C10H10O4")
    pool = {f"p{i}": GEN.Prov(formula_key=f1, min_seed_rank=1, kinds=1, hops=1, n_routes=1, seed_keys={"S1"})
            for i in range(10)}
    rz = {f"p{i}": 1.0 - 0.1 * i for i in range(10)}
    rz["p9"] = float("nan")
    keys = {"p0": "SEED", "p1": "KNOWN", "p2": "BAN", "p3": "A", "p4": "A", "p5": None, "p6": "B", "p7": "C",
            "p8": "D", "p9": "E"}
    calls = []

    def kf(s):
        calls.append(s)
        return keys[s]

    rows, st = GEN.rank_and_filter(pool, rz, {f1: 0.0}, {f1: {"KNOWN"}}, {"SEED"}, kf, 2.0887, 30.3994, top_n=3,
                                   banned={"BAN"})
    assert [r["key"] for r in rows] == ["A", "B", "C"]
    assert [r["gen_rank"] for r in rows] == [1, 2, 3]
    assert st["seed_key"] == 1 and st["known_key"] == 1 and st["banned_key"] == 1 and st["dup_key"] == 1
    assert st["no_key"] == 1 and "p8" not in calls and "p9" not in calls  # lazy: stops at top_n
    assert rows[0]["rank_score"] == pytest.approx(30.3994 * rz["p3"])


def test_ens4_cap_keeps_the_best_provenance_and_ignores_input_order():
    from pipeline.seed_edit_gen import generator as GEN
    f1 = _fk("C10H10O4")
    pool = {f"p{i:02d}": GEN.Prov(formula_key=f1, min_seed_rank=1 + i % 7, kinds=1, hops=1 + i % 2, n_routes=1 + i % 3,
                                  seed_keys={"S"}) for i in range(40)}
    kept = GEN.cap_pool(pool, 10)
    assert len(kept) == 10
    worst_kept = max(GEN.cap_order(k, v) for k, v in kept.items())
    assert all(GEN.cap_order(k, v) > worst_kept for k, v in pool.items() if k not in kept)
    shuffled = dict(sorted(pool.items(), key=lambda kv: random.Random(3).random()))
    assert GEN.cap_pool(shuffled, 10).keys() == kept.keys()
    assert GEN.cap_pool(pool, 0).keys() == pool.keys() and GEN.cap_pool(pool, 100).keys() == pool.keys()
    for name, cfg in GEN.CONFIGS.items():
        assert cfg.ens4_cap == 0 or name.startswith("D_"), name


def test_merge_blocal_marks_parent_routes():
    from pipeline.seed_edit_gen import generator as GEN
    f1 = _fk("C10H10O4")
    pool = {"x": GEN.Prov(formula_key=f1, min_seed_rank=4, kinds=1, hops=1, n_routes=1, seed_keys={"S"})}
    out = GEN.merge_blocal(pool, [{"smiles": "x", "formula_key": f1, "min_parent_rank": 2, "n_routes": 3,
                                   "parent_keys": ["P"]},
                                  {"smiles": "y", "formula_key": f1, "min_parent_rank": 7, "n_routes": 1,
                                   "parent_keys": ["Q"]}])
    assert out["x"].min_seed_rank == 2 and out["x"].kinds == 1 | GEN.A_BIT and out["x"].seed_keys == {"S", "parent:P"}
    assert out["y"].kinds == GEN.A_BIT and pool["x"].kinds == 1  # input untouched


# ----------------------------------------------------------------------------------------------------- ens4 scale
def test_ranker_z_reproduces_the_known_zscore_mean():
    """A known row mapped with its own molecule's statistics lands exactly on production's zscore_mean value."""
    from pipeline.isomer_rank import scorers
    from pipeline.seed_edit_gen import ens4 as ENS
    rng = np.random.default_rng(0)
    parts = rng.normal(0.2, [[0.05], [0.08], [0.03], [0.1]], size=(4, 40))
    mol = np.repeat([0, 1], 20)
    ref = scorers.combine_checkpoint_cosines([parts[k] for k in range(4)], mol, mode="zscore_mean")
    stats = [ENS.known_rk_stats(parts[:, mol == m]) for m in (0, 1)]
    got = ENS.ranker_z(parts, mol, stats)
    assert np.allclose(got, ref, atol=1e-12)


def test_ens4_parity_record():
    p = RESULTS / "ens4_parity.json"
    if not p.is_file():
        pytest.skip("parity record not written yet")
    r = json.loads(p.read_text())
    assert r["rows"] >= 200 and r.get("nan_mismatch", 0) == 0
    assert max(r["max_abs_diff"].values()) <= 1e-5
    assert r["ranker_z_vs_cube_zscore_mean_max_abs_diff"] <= 1e-6


# ------------------------------------------------------------------------------------------------- leak audit
def test_leak_audit_flags_a_planted_tier3b_congener_seed():
    pytest.importorskip("rdkit")
    import importlib.util
    spec = importlib.util.spec_from_file_location("y4_verify", RESULTS / "verify.py")
    V = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(V)
    from pipeline.formula_to_isomer import structures
    ans = "COc1cc(C=CC(=O)O)ccc1O"            # ferulic acid
    congener = "COc1cc(/C=C/C(=O)O)ccc1O"     # the answer's stereo form under another key: T = 1.0 >= 0.72
    far = "O=C(O)C=Cc1ccc(O)c(O)c1C"          # same formula, distant
    fk = _fk("C10H10O4")
    prod = "COc1cc(O)ccc1C=CC(=O)O"
    gen = {"formulas": [[fk, 0.0]], "seeds": [[1, "CONGENERKEY000", congener, fk], [2, "FARKEY00000000", far, fk]],
           "deleted": [], "df_keys": ["CONGENERKEY000", "FARKEY00000000"]}
    Q = {"molecule_id": "m", "gen": {"B_tier3b": gen},
         "eval": {"truth_keys": [structures.competition_key(ans)], "primary_smiles": ans}}
    rows = [{"key": structures.competition_key(prod), "smiles": prod, "formula_key": fk, "gen_rank": 1,
             "seed_keys": "CONGENERKEY000,FARKEY00000000"}]
    try:
        _, v, _, mt, _ = V.check_molecule((Q, {("B_tier3b", "C_K10"): rows}, set(), {}))
    except FileNotFoundError:
        pytest.skip("formula index not installed")
    assert v.get("seed_tier3b_congener", 0) == 1 and v.get("seed_not_an_allowed_seed", 0) == 0
    assert mt["seed_B_tier3b"] >= 0.72


# ---------------------------------------------------------------------------------------------- repository rules
def test_no_lines_in_stage_or_config():
    try:
        base = subprocess.run(["git", "merge-base", "HEAD", "main"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("no main branch to compare with")
    d = subprocess.run(["git", "diff", "--numstat", base, "--", "pipeline/isomer_rank/stage.py", "pipeline/config.py"],
                       cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    assert d == "", d


def test_built_pool_parquet_is_label_free():
    from pipeline.paths import OUT
    from pipeline.seed_edit_gen import placer_schema as S
    from pipeline.seed_edit_gen import plugin as PL
    p = OUT / "w16b_y4_seed_edit_gen" / "seed_edit_pools_dev23.parquet"
    if not p.is_file():
        pytest.skip("pool parquet not built here")
    import pyarrow.parquet as pq
    names = set(pq.read_schema(p).names)
    assert not names & PL.FORBIDDEN_COLUMNS and not (names - set(PL.BOOKKEEPING)) & S.FORBIDDEN_INPUTS
    pools = PL.placer_pools(p, top=12)
    assert pools
    for rows in list(pools.values())[:200]:
        assert len(rows) <= 12
        for r in rows:
            c = S.PluginCandidate.from_mapping(r)
            assert set(c.scores) == set(PL.SCORE_FIELDS)
