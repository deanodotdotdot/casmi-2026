"""W16 Probe 3 `c3-generated-pool-only`: the C3 placer's whole generated pool as a probe submission.

Covers: probe registration and deploy parity, the loud failure without the sidecar, the refusal of non-novel,
database-source and known-key rows, promoted molecules still emitting their pool, the sort order (NaN last), the
dedup by key, the cap at 25 and the filler padding; the live stage's sidecar (populated, empty, non-episode fallback,
known keys stripped) and an unchanged ranked list with and without `out_dir`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline import submission as SUB
from pipeline.c3_placer import live_stage as LS
from pipeline.deploy import kaggle_upload as KU
from pipeline.tests.test_w16_c3_sub1_live import _ckpt_and_config, _deep_reach_mock, _spectra

pytestmark = pytest.mark.slow

PROBE = "c3-generated-pool-only"
FILL_KEYS = {k for _, k in SUB.PROBE_FILLERS}


# ----------------------------------------------------------------------------- registration


def test_registered_and_parity_with_kaggle_upload():
    assert PROBE in SUB.PROBE_CLASS_ADDITIVE and PROBE in SUB.PROBES and PROBE in SUB.NO_SEED_PROBES
    assert tuple(KU.PROBES) == tuple(SUB.PROBES)
    assert set(KU.NO_SEED_PROBES) == set(SUB.NO_SEED_PROBES)
    SUB.check_probe(PROBE, None)
    with pytest.raises(ValueError):
        SUB.check_probe(PROBE, 0)
    assert SUB.build_arg_parser().parse_args(["--spectra", "s", "--out", "o", "--probe", PROBE]).probe == PROBE
    assert SUB.GENERATED_POOL_FILE == LS.GENERATED_POOL_FILE
    assert tuple(SUB.GENERATED_POOL_COLUMNS) == tuple(LS.GENERATED_POOL_COLUMNS) == tuple(LS.GENERATED_POOL_SCHEMA.names)


# ----------------------------------------------------------------------------- submission side


def _ranked_dir(tmp_path: Path, pool: list[dict] | None, *, promoted_m1: bool = True) -> Path:
    d = tmp_path / "isomer_rank"
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in ("m1", "m2"):
        for r in range(1, 4):
            rows.append({"molecule_id": m, "rank": r, "key": f"{m.upper()}KNOWN{r:08d}"[:14], "smiles": "C" * (r + 6),
                         "source": "index", "promoted": bool(promoted_m1 and m == "m1" and r == 1), "score": 10.0 - r})
    pd.DataFrame(rows).to_parquet(d / "ranked.parquet", index=False)
    pd.DataFrame({"molecule_id": ["m1", "m2", "m3"]}).to_parquet(d / "molecules.parquet", index=False)
    if pool is not None:
        pq.write_table(pa.Table.from_pylist(pool, schema=LS.GENERATED_POOL_SCHEMA), d / SUB.GENERATED_POOL_FILE)
    return d


def _g(m, k, p, sp, src="reach1hop", nov=True, smi=None):
    return {"molecule_id": m, "key": k, "smiles": smi or "CCCCCCCCO",
            "source": src, "p_live": p, "sp_neural": sp, "is_novel": nov}


def test_missing_sidecar_fails_loudly(tmp_path):
    d = _ranked_dir(tmp_path, None)
    with pytest.raises(FileNotFoundError, match="c3_generated_pool"):
        SUB.guesses(d, probe=PROBE)
    with pytest.raises(FileNotFoundError):
        SUB.apply_class_probe(pd.read_parquet(d / "ranked.parquet"), ["m1"], PROBE, ranked_dir=None)


@pytest.mark.parametrize("bad", [dict(nov=False), dict(src="index"), dict(src="Library"), dict(src="db")])
def test_refuses_non_novel_and_db_rows(tmp_path, bad):
    d = _ranked_dir(tmp_path, [_g("m1", "GENKEY00000001", 0.5, 1.0), _g("m1", "GENKEY00000002", 0.4, 1.0, **bad)])
    with pytest.raises(ValueError, match="not novel or from a database source"):
        SUB.guesses(d, probe=PROBE)


def test_refuses_known_key_leak(tmp_path):
    d = _ranked_dir(tmp_path, [_g("m2", "M2KNOWN0000000", 0.9, 1.0)])
    with pytest.raises(ValueError, match="known database rows"):
        SUB.guesses(d, probe=PROBE)


def test_order_dedup_promoted_and_padding(tmp_path):
    nan = float("nan")
    pool = [
        _g("m1", "GENKEYAAAAAAAD", 0.10, 5.0, smi="CCCCCCCCO"),
        _g("m1", "GENKEYAAAAAAAB", 0.30, 1.0, smi="CCCCCCCCN"),
        _g("m1", "GENKEYAAAAAAAC", 0.30, 2.0, smi="CCCCCCCCS"),
        _g("m1", "GENKEYAAAAAAAA", 0.30, 2.0, smi="CCCCCCCCCl"),   # ties C on (p, sp): key breaks the tie
        _g("m1", "GENKEYAAAAAAAE", nan, 9.0, smi="CCCCCCCCF"),     # NaN p_live: last
        _g("m1", "GENKEYAAAAAAAF", 0.05, nan, smi="CCCCCCCCBr"),
        _g("m1", "GENKEYAAAAAAAB", 0.01, 0.0, src="twohop", smi="CCCCCCCCN"),  # duplicate key: the best copy wins
        _g("m2", "GENKEYBBBBBBBA", -1.0, 3.0, src="twohop", smi="CCCCCCCCCO"),  # fallback row (no episode)
    ]
    d = _ranked_dir(tmp_path, pool)
    g = SUB.guesses(d, probe=PROBE).set_index("molecule_id")
    k1 = g.loc["m1", "keys"]
    assert k1[:6] == ["GENKEYAAAAAAAA", "GENKEYAAAAAAAC", "GENKEYAAAAAAAB", "GENKEYAAAAAAAD", "GENKEYAAAAAAAF",
                      "GENKEYAAAAAAAE"]
    assert len(k1) == 25 and set(k1[6:]) <= FILL_KEYS and len(set(k1)) == 25
    assert g.loc["m2", "keys"][0] == "GENKEYBBBBBBBA" and set(g.loc["m2", "keys"][1:]) <= FILL_KEYS
    assert set(g.loc["m3", "keys"]) <= FILL_KEYS and len(g.loc["m3", "keys"]) == 25
    for m in g.index:
        assert len(g.loc[m, "smiles"].split(";")) == 25
    known = set(pd.read_parquet(d / "ranked.parquet")["key"])
    assert not known & {k for ks in g["keys"] for k in ks}
    info = g.attrs.get("probe_class_info") or SUB.guesses(d, probe=PROBE).attrs["probe_class_info"]
    assert "2/3 molecules" in info and "1 promoted-Rank-1 molecules emit their pool" in info  # m1 is promoted


def test_cap_at_25(tmp_path):
    pool = [_g("m1", f"GENKEY{i:08d}", 1.0 - i / 100, 0.0, smi="C" * 8 + "O" * (i + 1)) for i in range(40)]
    d = _ranked_dir(tmp_path, pool)
    g = SUB.guesses(d, probe=PROBE).set_index("molecule_id")
    assert g.loc["m1", "keys"] == [f"GENKEY{i:08d}" for i in range(25)]


def test_fillers_are_under_90_da():
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt

    for s, _ in SUB.PROBE_FILLERS:
        assert ExactMolWt(Chem.MolFromSmiles(s)) < 90.0


# ----------------------------------------------------------------------------- live stage sidecar


def test_generated_pool_table_strips_known_and_db_and_adds_fallback():
    frames = {"m1": pd.DataFrame({"key": ["KNOWN000000001", "KNOWN000000002"]}),
              "m2": pd.DataFrame({"key": ["KNOWN000000003"]})}
    ep_rows = [
        {"molecule_id": "m1", "key": "GEN00000000001", "smiles": "CCO", "source": "reach1hop", "p_live": 0.2,
         "sp_neural": 1.0, "is_novel": True},
        {"molecule_id": "m1", "key": "GEN00000000001", "smiles": "CCO", "source": "twohop", "p_live": 0.4,
         "sp_neural": 0.5, "is_novel": True},
        {"molecule_id": "m1", "key": "KNOWN000000001", "smiles": "CCN", "source": "reach1hop", "p_live": 0.9,
         "sp_neural": 1.0, "is_novel": True},  # a known key: stripped
        {"molecule_id": "m1", "key": "GEN00000000009", "smiles": "CCS", "source": "known", "p_live": 0.9,
         "sp_neural": 1.0, "is_novel": True},  # a DB source: stripped
    ]
    tbl, st = LS.generated_pool_table(
        ep_rows, molecules=["m1", "m2", "m3"], frames=frames, episode_mols={"m1"},
        novels_by_mol={"m1": [{"key": "GEN00000000077", "smiles": "C", "sp_neural": 3.0}],  # m1 has an episode: unused
                       "m2": [{"key": "GEN00000000002", "smiles": "CCCO", "sp_neural": 2.0},
                              {"key": "KNOWN000000003", "smiles": "CCCN", "sp_neural": 9.0}]},
        plug={"twohop": {"m3": [{"key": "GEN00000000003", "smiles": "CCCCO"}]}})
    df = tbl.to_pandas()
    assert tbl.schema == LS.GENERATED_POOL_SCHEMA
    assert list(df["key"]) == ["GEN00000000001", "GEN00000000002", "GEN00000000003"]
    assert df.loc[0, "p_live"] == 0.4 and df.loc[0, "source"] == "twohop"
    assert list(df["p_live"][1:]) == [-1.0, -1.0] and np.isnan(df.loc[2, "sp_neural"])
    assert list(df["source"][1:]) == ["reach1hop", "twohop"] and df["is_novel"].all()
    assert st == {"rows": 3, "molecules": 3, "dropped": 3}


def _stage_kw(tmp_path):
    from pipeline.isomer_rank import deep_reach_stage as DRS

    kw = _deep_reach_mock(tmp_path)
    cap: dict = {}
    ranked, mt, _ = DRS.apply_deep_reach_post_stage(**kw, capture=cap)
    n = 6
    return dict(
        ranked_pre=kw["ranked"], ranked=ranked, mt=mt, capture=cap, molecules=["m1"], mol=np.zeros(n, np.int64),
        keys=kw["keys"], col=kw["col"], s=kw["s"], short=None, library=np.zeros(n), formula_llr=np.zeros(n),
        raw={"glacier": np.full(n, 0.5), "flare_v1": np.full(n, 0.1), "flare_v2": np.full(n, 0.2),
             "iceberg": np.full(n, np.nan), "ranker": np.linspace(1, 0, n)},
        spectra_path=_spectra(tmp_path), candidates_dir=None, opts={"c3_placer_config": str(_ckpt_and_config(tmp_path))},
        mode_reference=None, mode_hide=None, keep=25, scorer_kw={"virtual_scorer_fn": kw["virtual_scorer_fn"]},
        processes=1, log=lambda *_: None)


def test_live_sidecar_populated_and_ranked_unchanged(tmp_path):
    kw = _stage_kw(tmp_path)
    r0, m0, i0 = LS.apply_c3_placer_post_stage(**kw)
    out = tmp_path / "out"
    dbg: dict = {}
    r1, m1, i1 = LS.apply_c3_placer_post_stage(**kw, out_dir=out, debug=dbg)
    assert r0.equals(r1) and m0.equals(m1)
    assert {k: v for k, v in i0.items() if k not in ("seconds", "timing_s")} == \
        {k: v for k, v in i1.items() if k not in ("seconds", "timing_s")}
    pool = pq.read_table(out / LS.GENERATED_POOL_FILE)
    assert pool.schema == LS.GENERATED_POOL_SCHEMA and pool.num_rows > 0
    df = pool.to_pandas()
    c = dbg["cands"]
    nov = c[c["is_novel"].astype(bool)]
    assert set(df["key"]) == set(nov["key"].astype(str))
    known = set(kw["keys"].to_pylist())
    assert not set(df["key"]) & known and df["is_novel"].all()
    assert (df["p_live"].between(0.0, 1.0)).all()
    i = list(dbg["episode_id"]).index("live:m1")
    pm = dict(zip(dbg["keys"][i], dbg["prob"][i]))
    for k, p in zip(df["key"], df["p_live"]):
        assert p == pytest.approx(float(pm[k]), abs=0.0)
    assert not list(out.glob(".c3_generated_pool.*"))  # the temporary file is gone


def test_live_sidecar_empty_when_no_episode(tmp_path):
    kw = _stage_kw(tmp_path)
    kw["capture"] = {**kw["capture"], "novels_ready_by_mol": {}}
    out = tmp_path / "out"
    r1, _, info = LS.apply_c3_placer_post_stage(**kw, out_dir=out)
    assert info["episodes"] == 0 and r1.equals(kw["ranked"])
    pool = pq.read_table(out / LS.GENERATED_POOL_FILE)
    assert pool.num_rows == 0 and pool.schema == LS.GENERATED_POOL_SCHEMA


def test_fusion_passes_out_dir():
    src = (Path(__file__).resolve().parents[1] / "isomer_rank" / "fusion.py").read_text()
    assert "processes=processes, log=log, out_dir=target_out)" in src


def test_default_off_bit_exact_with_and_without_sidecar(tmp_path):
    """The sidecar write is a no-op on the ranked list: numeric columns max_abs_diff == 0.0, every column
    array_equal; and the probe-OFF submission rows ignore the sidecar."""
    kw = _stage_kw(tmp_path)
    r0, m0, _ = LS.apply_c3_placer_post_stage(**kw)
    r1, m1, _ = LS.apply_c3_placer_post_stage(**kw, out_dir=tmp_path / "out")
    a, b = r0.to_pandas(), r1.to_pandas()
    for c in a.columns:
        if pd.api.types.is_float_dtype(a[c]):
            max_abs_diff = float(np.nanmax(np.abs(a[c].to_numpy() - b[c].to_numpy()), initial=0.0))
            assert max_abs_diff == 0.0
            assert np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True)
        else:
            assert a[c].tolist() == b[c].tolist()
    assert m0.equals(m1)
    d = _ranked_dir(tmp_path / "sub", None)
    g_off = SUB.guesses(d)
    pq.write_table(pa.Table.from_pylist([_g("m1", "GENKEY00000001", 0.5, 1.0)], schema=LS.GENERATED_POOL_SCHEMA),
                   d / SUB.GENERATED_POOL_FILE)
    g_off2 = SUB.guesses(d)
    assert g_off.equals(g_off2)


def test_sidecar_p_live_parity_with_placer_softmax(tmp_path):
    """Live sidecar p_live vs the placer's own softmax probabilities of the same (episode, key): max_diff == 0.0."""
    kw = _stage_kw(tmp_path)
    dbg: dict = {}
    LS.apply_c3_placer_post_stage(**kw, out_dir=tmp_path / "out", debug=dbg)
    df = pd.read_parquet(tmp_path / "out" / LS.GENERATED_POOL_FILE)
    i = list(dbg["episode_id"]).index("live:m1")
    pm = dict(zip(dbg["keys"][i], dbg["prob"][i].astype(np.float64)))
    ref = np.array([pm[k] for k in df["key"]], np.float64)
    max_diff = float(np.max(np.abs(ref - df["p_live"].to_numpy(np.float64))))
    assert max_diff == 0.0
    np.testing.assert_allclose(df["p_live"].to_numpy(np.float64), ref, rtol=0, atol=0)
    c = dbg["cands"]
    nov = c[c["is_novel"].astype(bool)].set_index("key")
    np.testing.assert_allclose(df["sp_neural"].to_numpy(np.float64),
                               pd.to_numeric(nov.loc[df["key"], "sp_neural"]).to_numpy(np.float64), rtol=0, atol=0)
