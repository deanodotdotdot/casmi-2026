"""W16 Submission #1 live wiring of the Big 1C Class 3 placer (`pipeline/c3_placer/live_stage.py`).

Covers: the option and its deploy parity, bit-exact default OFF (the deep-reach capture changes nothing), the bundle
config's checks, the live stage end to end on the deep-reach mock (rank-1 lock, promoted rows, schema), the
episode built from a live state against the offline builder, the label-free condition label, and the code path of
the model on an offline-shaped episode table.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import torch

from pipeline import config as CFG
from pipeline.c3_placer import episodes as EP
from pipeline.c3_placer import features as FE
from pipeline.c3_placer import live_stage as LS
from pipeline.c3_placer import model as M
from pipeline.c3_placer import placement as P
from pipeline.c3_placer import schema as S

ROOT = Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------------------- option, profile and deploy parity


def test_option_declared_once_default_off_and_in_notebook():
    spec = CFG.SPEC_BY_KEY["c3_placer_config"]
    assert spec.default is None and spec.kind == "path" and spec.kaggle_filename
    assert spec.notebook_const == "C3_PLACER_CONFIG"
    assert CFG.PipelineConfig().c3_placer_config is None
    nb = (ROOT / "pipeline/deploy/notebook.py").read_text()
    assert "\nC3_PLACER_CONFIG = None" in nb


@pytest.mark.parametrize("profile", ["w16_sub1_c3_placer", "w16_sub1_c3_placer_twohop"])
def test_profile_is_the_0494_stack_plus_the_placer_only(profile):
    base = json.loads((ROOT / "pipeline/profiles/w15_0492_anacross.json").read_text())["options"]
    new = json.loads((ROOT / f"pipeline/profiles/{profile}.json").read_text())["options"]
    assert set(new) - set(base) == {"c3_placer_config"}
    assert {k: v for k, v in new.items() if k != "c3_placer_config"} == base
    assert base["flare_checkpoint"].endswith("flare_v1_last.pt")
    assert base["spectral_combiner_v2"].endswith("combiner_v2/combiner_v2.json")
    pc = CFG.PipelineConfig.from_profile(profile)
    assert Path(pc.c3_placer_config).is_file()


def test_shipped_config_is_rank23_strict_on_one_hop_rows():
    cfg = json.loads((ROOT / "pipeline/results/w16_c3_sub1_live/c3_placer_sub1_reach.json").read_text())
    assert cfg["schema"] == LS.SCHEMA
    assert cfg["policy"]["mode"] == "rank23_strict"
    assert cfg["episode"]["reach_order"] == "sp_neural"
    assert not any(bool(g.get("enabled")) for g in cfg.get("generators", {}).values())


def test_notebook_resolves_the_config_by_file_name(tmp_path):
    seen = []

    def one(name):
        seen.append(name)
        return tmp_path / name

    ns = {"C3_PLACER_CONFIG": "c3_placer_sub1_reach.json"}
    opts = CFG.notebook_stack_options(ns, one_fn=one, copy_fn=lambda p, tag: Path("/tmp") / tag / Path(p).name)
    assert seen == ["c3_placer_sub1_reach.json"]
    assert str(opts["c3_placer_config"]).endswith("c3_placer/c3_placer_sub1_reach.json")


def _ckpt_and_config(tmp_path: Path, **over) -> Path:
    torch.manual_seed(0)
    mdl = M.C3Placer(M.PlacerConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64))
    ck = tmp_path / "placer.pt"
    M.save_checkpoint(ck, mdl, {"test": True})
    from pipeline.c3_placer.gpu_score import sha256_file

    cfg = {"schema": LS.SCHEMA, "checkpoint": "placer.pt", "checkpoint_sha256": sha256_file(ck),
           "policy": {"mode": "rank23_strict", "theta": 0.0, "gamma": 0.0, "kmax_top": 2, "admit_gate": 0.0},
           "episode": {"m_reach": 12, "m_other": 12, "n_known": 5, "reach_order": "sp_neural"},
           "generators": {}, "anacross": False, "w13c1": False, "fail_open": False, **over}
    p = tmp_path / "c3.json"
    p.write_text(json.dumps(cfg))
    return p


def test_kaggle_bundle_ships_config_and_checkpoint(tmp_path):
    from pipeline.deploy import kaggle_upload as K

    p = _ckpt_and_config(tmp_path)
    specs = K.c3_placer_bundle_files(CFG.PipelineConfig(c3_placer_config=str(p)))
    assert [s.rsplit(":", 1)[1] for s in specs] == ["c3.json", "placer.pt"]
    assert K.c3_placer_bundle_files(CFG.PipelineConfig()) == []


# ----------------------------------------------------------------------------- config checks


def test_config_refuses_wrong_sha_unknown_generator_and_specialist_order(tmp_path):
    p = _ckpt_and_config(tmp_path, checkpoint_sha256="0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        LS.load_config(p)
    p = _ckpt_and_config(tmp_path, generators={"mystery": {"enabled": True}})
    with pytest.raises(ValueError, match="unknown c3_placer generator"):
        LS.load_config(p)
    p = _ckpt_and_config(tmp_path, episode={"reach_order": "specialist"})
    with pytest.raises(ValueError, match="sp_neural"):
        LS.load_config(p)
    p = _ckpt_and_config(tmp_path, policy={"mode": "rank99"})
    with pytest.raises(ValueError):
        LS.load_config(p)


def test_resolve_file_falls_back_to_the_config_dir(tmp_path):
    (tmp_path / "x.pt").write_bytes(b"1")
    assert LS.resolve_file("$INPUTS/somewhere/not/there/x.pt", tmp_path) == tmp_path / "x.pt"
    with pytest.raises(FileNotFoundError):
        LS.resolve_file("nothing_like_this_here.pt", tmp_path)


# ----------------------------------------------------------------------------- end to end on the deep-reach mock


def _deep_reach_mock(tmp_path):
    from pipeline.formula.rules import KEY_LAYOUT
    from pipeline.formula_to_isomer import structures
    from pipeline.formula_to_isomer.index import INDEX_FILE, KEYS_FILE, RECORD_FILE, SCHEMA, STARTS_FILE
    from pipeline.isomer_rank import combiner
    from pipeline.isomer_rank.fusion import MOLECULE_SCHEMA, RANKED_SCHEMA

    idx_dir = tmp_path / "mini_index"
    idx_dir.mkdir()
    fk = int(structures.neutral_form("Cc1ccccc1O").formula_key)
    cols_idx = {}
    for field in SCHEMA:
        if field.name == "key":
            cols_idx[field.name] = pa.array(["KNOWNSEED00001"], field.type)
        elif field.name == "smiles":
            cols_idx[field.name] = pa.array(["Cc1ccccc1O"], field.type)
        elif pa.types.is_boolean(field.type):
            cols_idx[field.name] = pa.array([False], field.type)
        elif pa.types.is_integer(field.type):
            cols_idx[field.name] = pa.array([0], field.type)
        elif pa.types.is_floating(field.type):
            cols_idx[field.name] = pa.array([0.0], field.type)
        else:
            cols_idx[field.name] = pa.array([""], field.type)
    with pa.OSFile(str(idx_dir / INDEX_FILE), "wb") as sink:
        with pa.ipc.new_file(sink, SCHEMA) as writer:
            writer.write_table(pa.table(cols_idx, schema=SCHEMA))
    np.save(idx_dir / KEYS_FILE, np.array([fk], dtype=np.uint64))
    np.save(idx_dir / STARTS_FILE, np.array([0, 1], dtype=np.int64))
    (idx_dir / RECORD_FILE).write_text(json.dumps({"versions": {"key_layout": KEY_LAYOUT}}), encoding="utf-8")
    keys_list = ["KNOWNSEED00001", "KNOWNKEY000002", "KNOWNKEY000003", "KNOWNKEY000004", "KNOWNKEY000005",
                 "KNOWNKEY000006"]
    smiles_list = ["Cc1ccccc1O", "CCO", "CCC", "CCCC", "CCCCC", "CCCCCC"]
    scores_list = [30.0, 28.0, 26.0, 20.0, 18.0, 16.0]
    ranked = pa.table({
        "molecule_id": pa.array(["m1"] * 6, pa.string()), "rank": pa.array([1, 2, 3, 4, 5, 6], pa.int32()),
        "key": pa.array(keys_list, pa.string()), "smiles": pa.array(smiles_list, pa.string()),
        "formula_key": pa.array([fk] * 6, pa.uint64()), "formula_rank": pa.array([1] * 6, pa.int32()),
        "score": pa.array(scores_list, pa.float64()), "prior": pa.array([0.0] * 6, pa.float64()),
        "formula": pa.array([0.0] * 6, pa.float64()), "spectral": pa.array(scores_list, pa.float64()),
        "fragment": pa.array([0.0] * 6, pa.float64()), "analogue": pa.array([0.0] * 6, pa.float64()),
        "library_cosine": pa.array([float("nan")] * 6, pa.float64()), "library_spectra": pa.array([0] * 6, pa.int32()),
        "promoted": pa.array([False] * 6, pa.bool_()), "source": pa.array(["index"] * 6, pa.string()),
        "simulated": pa.array([float("nan")] * 6, pa.float64())}, schema=RANKED_SCHEMA)
    mt = pa.table({"molecule_id": pa.array(["m1"], pa.string()), "status": pa.array(["ranked"], pa.string()),
                   "isomer_status": pa.array(["ok"], pa.string()), "n_candidates": pa.array([6], pa.int32()),
                   "n_guesses": pa.array([6], pa.int32()), "n_spectra": pa.array([1], pa.int32()),
                   "n_with_reference": pa.array([0], pa.int32()), "n_promoted": pa.array([0], pa.int32())},
                  schema=MOLECULE_SCHEMA)

    def scorer(flat, *, rk_stats=None, comb_offsets=None):
        return np.full(len(flat), 35.0), np.full(len(flat), 0.75)

    cfg = combiner.configure("formula-only", ["m1"], 1.0 / 3.0, log=lambda *_: None)
    opts = {"deep_reach": True, "deep_reach_kmax": 2, "deep_reach_min_place": 4, "deep_reach_sp_slot_margin": 1.0}
    kw = dict(ranked=ranked, mt=mt, molecules=["m1"], mol=np.zeros(6, dtype=np.int64),
              keys=pa.array(keys_list, pa.string()),
              col={"formula_key": np.full(6, fk, np.uint64), "formula_rank": np.ones(6, np.int64)},
              kept=np.arange(6, dtype=np.int64),
              s={"spectral": np.array(scores_list, np.float64), "formula": np.zeros(6, np.float64),
                 "prior": np.zeros(6), "score": np.array(scores_list)},
              term=np.zeros(6, np.float64), short=None, spec={}, spectra_path=tmp_path / "unused.parquet", c_record={},
              cfg=cfg, opts=opts, reference=None, mode_hide=None, ranker=None, glacier=None, combiner_v2_cfg=None,
              cv2_new_sp_short=None, per_ckpt_cos=None, raw_ranker_cos_before_flare=None,
              raw_glacier_before_iceberg=None, raw_fl_v1_short=None, raw_fl_v2_short=None, raw_ice_short=None,
              eff_neg_null_energy="35ev", keep=25, processes=1, index_path=idx_dir, virtual_scorer_fn=scorer,
              log=lambda *_: None)
    return kw


def _spectra(tmp_path):
    p = tmp_path / "spectra.parquet"
    pd.DataFrame({"molecule_id": ["m1"], "spectrum_id": ["s1"], "ms2_mzs": [[50.0, 77.0]],
                  "ms2_normalized_intensities": [[1.0, 0.5]], "adduct": ["[M+H]+"], "ionization_mode": ["positive"],
                  "instrument_type": ["timsTOF"], "precursor_mz": [109.06], "collision_energy_ev": [[20.0]]}
                 ).to_parquet(p, index=False)
    return p


def test_capture_leaves_the_deep_reach_output_bit_exact(tmp_path):
    from pipeline.isomer_rank import deep_reach_stage as DRS

    kw = _deep_reach_mock(tmp_path)
    r0, m0, t0 = DRS.apply_deep_reach_post_stage(**kw)
    cap: dict = {}
    r1, m1, t1 = DRS.apply_deep_reach_post_stage(**kw, capture=cap)
    assert r0.equals(r1) and m0.equals(m1)
    assert {k: v for k, v in t0.items() if k != "seconds"} == {k: v for k, v in t1.items() if k != "seconds"}
    assert cap["novels_ready_by_mol"].get("m1") and "known_sp_all" in cap


def test_live_stage_end_to_end_on_the_mock_keeps_rank1_and_schema(tmp_path):
    from pipeline.isomer_rank import deep_reach_stage as DRS
    from pipeline.isomer_rank.fusion import MOLECULE_SCHEMA, RANKED_SCHEMA

    kw = _deep_reach_mock(tmp_path)
    cap: dict = {}
    ranked, mt, _ = DRS.apply_deep_reach_post_stage(**kw, capture=cap)
    cfgp = _ckpt_and_config(tmp_path)
    dbg: dict = {}
    n = 6
    new, new_mt, info = LS.apply_c3_placer_post_stage(
        ranked_pre=kw["ranked"], ranked=ranked, mt=mt, capture=cap, molecules=["m1"], mol=np.zeros(n, np.int64),
        keys=kw["keys"], col=kw["col"], s=kw["s"], short=None, library=np.zeros(n), formula_llr=np.zeros(n),
        raw={"glacier": np.full(n, 0.5), "flare_v1": np.full(n, 0.1), "flare_v2": np.full(n, 0.2),
             "iceberg": np.full(n, np.nan), "ranker": np.linspace(1, 0, n)},
        spectra_path=_spectra(tmp_path), candidates_dir=None, opts={"c3_placer_config": str(cfgp)},
        mode_reference=None, mode_hide=None, keep=25, scorer_kw={"virtual_scorer_fn": kw["virtual_scorer_fn"]},
        processes=1, log=lambda *_: None, debug=dbg)
    assert new.schema == RANKED_SCHEMA and new_mt.schema == MOLECULE_SCHEMA
    assert info["episodes"] == 1 and "failed" not in info
    base = ranked.column("key").to_pylist()
    fin = new.column("key").to_pylist()
    assert fin[0] == base[0]  # rank23_strict: slot 1 never moves
    assert sorted(new.column("rank").to_pylist()) == list(range(1, len(fin) + 1))
    assert len(set(fin)) == len(fin)
    # theta = gamma = 0: the best generated row is placed at slot 2 or 3 (or already sits there).
    nov = set(dbg["cands"].loc[dbg["cands"].is_novel, "key"])
    assert nov and set(fin[1:3]) & nov
    q = dbg["queries"].iloc[0]
    assert q["condition"] == LS.LIVE_CONDITION and json.loads(q["truth_json"]) == []
    gen = new.to_pandas()
    gen = gen[gen.source.str.startswith("c3_placer:")]
    assert (gen.prior == 0.0).all() and (~gen.promoted).all()


def test_fail_open_keeps_the_base_and_strict_raises(tmp_path):
    from pipeline.isomer_rank import deep_reach_stage as DRS

    kw = _deep_reach_mock(tmp_path)
    cap: dict = {}
    ranked, mt, _ = DRS.apply_deep_reach_post_stage(**kw, capture=cap)
    common = dict(ranked_pre=kw["ranked"], ranked=ranked, mt=mt, capture=cap, molecules=["m1"],
                  mol=np.zeros(6, np.int64), keys=kw["keys"], col=kw["col"], s=kw["s"], short=None, library=None,
                  formula_llr=None, raw={}, spectra_path=tmp_path / "missing.parquet", candidates_dir=None,
                  mode_reference=None, mode_hide=None, keep=25, scorer_kw={}, log=lambda *_: None)
    p_open = _ckpt_and_config(tmp_path, fail_open=True)
    out, _, info = LS.apply_c3_placer_post_stage(opts={"c3_placer_config": str(p_open)}, **common)
    assert out.equals(ranked) and "failed" in info
    p_strict = _ckpt_and_config(tmp_path, fail_open=False)
    with pytest.raises(Exception):
        LS.apply_c3_placer_post_stage(opts={"c3_placer_config": str(p_strict)}, **common)


# ----------------------------------------------------------------------------- features: live state -> offline builder


def _live_state():
    df = pd.DataFrame({"cand": np.arange(7), "key": [f"K{i}" for i in range(7)], "formula_key": [11] * 4 + [12] * 3,
                       "formula_llr": [2.0] * 4 + [1.0] * 3, "prior": np.linspace(1, 0, 7),
                       "in_shortlist": [True] * 6 + [False], "lib": [0.9, 0.2, np.nan, 0.1, 0.0, 0.3, np.nan],
                       "glacier_v2": np.linspace(0.6, 0.3, 7), "flare_v1": np.linspace(0.2, 0.1, 7),
                       "flare_v2": np.linspace(0.3, 0.1, 7), "iceberg_bf": [np.nan] * 7,
                       "cos_ens4": np.linspace(1.0, -1.0, 7)})
    pre = [{"key": f"K{i}", "smiles": "C" * (i + 1), "promoted": i == 0, "formula": 0.5, "formula_key": 11 if i < 4 else 12,
            "formula_rank": 1 if i < 4 else 2} for i in range(7)]
    post = pre[:2] + [{"key": "N1", "smiles": "CO", "promoted": False, "formula": 0.5, "formula_key": 11}] + pre[2:]
    nov = [{"key": f"N{j}", "smiles": "C" * j + "O", "formula_key": 11, "sp_neural": 5.0 - j, "ranker_z": 0.1 * j,
            "glacier_v2": 0.4, "flare_v1": 0.1, "flare_v2": 0.2, "iceberg_bf": np.nan, "parent_modcos": 0.7,
            "parent_n_matched": 5, "n_routes": 1, "min_seed_rank": 2} for j in range(1, 16)]
    known_sp = np.linspace(10, 4, 7)
    return df, pre, post, nov, known_sp


def test_live_episode_uses_the_offline_builder_features():
    df, pre, post, nov, ksp = _live_state()
    rep, raw_sp = LS.build_rep("m", df, pre, post, nov, ksp)
    q, c = EP.build_episode(rep, condition=LS.LIVE_CONDITION, episode_id="live:m", cluster_id="m", fold="live",
                            raw_sp=raw_sp, w13c1={}, w13c1_novel={}, query_meta={}, reach_order="sp_neural")
    known = [r for r in c if not r["is_novel"]]
    gen = [r for r in c if r["is_novel"]]
    assert [r["key"] for r in known] == ["K0", "K1", "K2", "K3", "K4"]
    assert known[0]["glacier_v2"] == pytest.approx(0.6) and known[0]["ranker_z"] == pytest.approx(1.0)
    assert known[0]["sp_neural"] == pytest.approx(10.0) and known[0]["lib_sim"] == pytest.approx(0.9)
    # Rows already in the base first (N1), then by sp_neural (N2, N3, ...), capped at m_reach = 12.
    assert [r["key"] for r in gen][:3] == ["N1", "N2", "N3"] and len(gen) == 12
    assert all(r["min_parent_rank"] == 2 for r in gen)
    assert q["promoted"] == 1.0 and q["max_lib_sim"] == pytest.approx(0.9)
    assert json.loads(q["promoted_json"]) == ["K0"]
    assert q["known_spectral_margin"] == pytest.approx((10.0 + 0.5) - (9.0 + 0.5))


def test_condition_label_and_truth_are_not_model_inputs():
    df, pre, post, nov, ksp = _live_state()
    rep, raw_sp = LS.build_rep("m", df, pre, post, nov, ksp)
    torch.manual_seed(1)
    mdl = M.C3Placer(M.PlacerConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64)).eval()
    outs = []
    for cond in ("A_noref", "B_tier3b"):
        rep2 = {**rep, "truth_keys": ["N3"] if cond.startswith("B") else []}
        q, c = EP.build_episode(rep2, condition=cond, episode_id="e", cluster_id="m", fold="0", raw_sp=raw_sp,
                                w13c1={}, query_meta={}, reach_order="sp_neural")
        with torch.no_grad():
            o = mdl(FE.collate(pd.DataFrame([q]), pd.DataFrame(c).drop(columns=["is_truth"])))
        outs.append(torch.softmax(o["logits"], -1).numpy())
    assert np.array_equal(outs[0], outs[1])


def test_live_model_path_equals_train_predict():
    from pipeline.c3_placer import train as T

    df, pre, post, nov, ksp = _live_state()
    rep, raw_sp = LS.build_rep("m", df, pre, post, nov, ksp)
    q, c = EP.build_episode(rep, condition="A_noref", episode_id="e", cluster_id="m", fold="0", raw_sp=raw_sp,
                            w13c1={}, query_meta={}, reach_order="sp_neural")
    torch.manual_seed(2)
    mdl = M.C3Placer(M.PlacerConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64)).eval()
    qd, cd = pd.DataFrame([q]), pd.DataFrame(c)
    p_tr, a_tr = T.predict(mdl, qd, cd)
    with torch.no_grad():
        o = mdl(FE.collate(qd, cd))
    p = torch.softmax(o["logits"], -1)[:, 1:].numpy()[0, :len(c)]
    assert np.max(np.abs(p - p_tr["e"])) == 0.0
    assert float(torch.sigmoid(o["admit"])[0]) == pytest.approx(a_tr["e"], abs=0)


def test_rank23_strict_and_promoted_rows_hold_for_any_probabilities():
    rng = np.random.default_rng(0)
    base = [f"K{i}" for i in range(25)]
    nov = [f"N{i}" for i in range(6)]
    for _ in range(200):
        probs = {k: float(v) for k, v in zip(base + nov, rng.dirichlet(np.ones(31)))}
        prom = ["K0", "K1"] if rng.random() < 0.3 else []
        pol = P.Policy("rank23_strict", theta=0.0, gamma=float(rng.uniform(0, 2)), kmax_top=2)
        fin = P.place(base, probs, nov, pol, promoted_keys=prom)
        P.assert_rank1_locked(base, fin)
        for k in prom:
            assert fin.index(k) == base.index(k)


def test_rewrite_ranked_inserts_a_new_generated_row_and_renumbers():
    from pipeline.isomer_rank.fusion import MOLECULE_SCHEMA, RANKED_SCHEMA

    rows = [{"molecule_id": "m", "rank": i + 1, "key": f"K{i}", "smiles": "C", "formula_key": 1, "formula_rank": 1,
             "score": 1.0, "prior": 0.0, "formula": 0.0, "spectral": 1.0, "fragment": None, "analogue": None,
             "library_cosine": float("nan"), "library_spectra": 0, "promoted": False, "source": "index",
             "simulated": float("nan")} for i in range(4)]
    ranked = pa.Table.from_pylist(rows, schema=RANKED_SCHEMA)
    mt = pa.Table.from_pylist([{"molecule_id": "m", "status": "ranked", "isomer_status": "ok", "n_candidates": 4,
                                "n_guesses": 4, "n_spectra": 1, "n_with_reference": 0, "n_promoted": 0}],
                              schema=MOLECULE_SCHEMA)
    nr = LS._novel_ranked_row("m", {"key": "N", "smiles": "CO", "formula_key": 1, "sp_neural": 2.0, "glacier_v2": 0.5},
                              {}, (0.0, 1), "c3_placer:reach1hop")
    out, mt2 = LS.rewrite_ranked(ranked, mt, {"m": ["K0", "N", "K1", "K2"]}, {"m": {"N": nr}}, keep=25)
    assert out.column("key").to_pylist() == ["K0", "N", "K1", "K2", "K3"]
    assert out.column("rank").to_pylist() == [1, 2, 3, 4, 5]
    assert mt2.column("n_guesses").to_pylist() == [5]


def test_enabled_generator_must_exist_in_this_build(tmp_path):
    import importlib.util

    p = _ckpt_and_config(tmp_path, generators={"twohop": {"enabled": True}})
    if importlib.util.find_spec("pipeline.c3_placer.live_twohop") is None:
        with pytest.raises(ValueError, match="not in this build"):
            LS.load_config(p)
    p = _ckpt_and_config(tmp_path, generators={"twohop": {"enabled": False}})
    assert LS.load_config(p)["generators"] == {}


# ----------------------------------------------------------------------------- two-hop generator (live_twohop.py)


def test_twohop_vendored_beam_tables_are_the_archived_module():
    src = (ROOT / "pipeline/results/w16_big1_unfilt_2hop/archived_prm.py").read_text()
    vend = (ROOT / "pipeline/c3_placer/twohop_prm.py").read_text()
    assert vend.split("\n", 2)[2] == src
    assert "pipeline.results" not in "".join(l for l in vend.splitlines() if l.startswith(("import", "from")))


def test_twohop_matches_the_offline_generator_helpers():
    from pipeline.c3_placer import live_twohop as LT
    from pipeline.isomer_rank import combiner
    from pipeline.evaluation import boardsim_ac_data as BAD

    assert LT.DEFAULTS["formula_weight"] == round(float(combiner.resolve(BAD.DEFAULT_WEIGHT_SET)["a"]), 4)
    df = pd.DataFrame({"formula_key": [5, 5, 7, 9, 11], "formula_llr": [1.0, 3.0, 2.0, 2.0, -1.0]})
    assert LT.blind_top3(df) == [(5, 3.0), (7, 2.0), (9, 2.0)]  # ties keep first appearance (stable)
    top = [{"rank": r, "parent_ik14": f"P{r:02d}", "parent_smiles": "C", "parent_formula_key": 1, "score_modcos": 0.5,
            "n_matched": 3, "score_hybrid": 0.4} for r in range(1, 51)]
    par = LT.condition_parents(top, {"P01", "P03"}, 25)
    assert [p["parent_key"] for p in par[:3]] == ["P02", "P04", "P05"] and len(par) == 25
    assert [p["parent_rank"] for p in par] == list(range(1, 26)) and par[0]["retrieval_rank"] == 2
    z = LT.zscore([1.0, 2.0, 3.0])
    assert abs(z.mean()) < 1e-12 and abs(z.std() - 1.0) < 1e-12 and np.all(LT.zscore([2.0, 2.0]) == 0.0)


def test_parent_retrieval_ranks_by_hybrid_and_excludes_shortlist_and_window():
    from pipeline.c3_placer import parent_pool as PP

    # A hand-built pool of 4 parents with one spectrum each (positive mode).
    pool = PP.ParentPool.__new__(PP.ParentPool)
    peaks = {0: ([50.0, 77.0, 91.0], [1.0, 0.5, 0.2]), 1: ([50.0, 77.0], [1.0, 0.4]), 2: ([50.0, 77.0, 91.0], [1.0, 0.5, 0.2]),
             3: ([300.0], [1.0])}
    pool.ik14 = np.array(["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD"])
    pool.smiles = ["CCO", "CCN", "CCC", "CCCl"]
    pool.formula_key = np.array([1, 2, 3, 4], np.uint64)
    pool.mass = np.array([150.0, 152.0, 151.0, 900.0])
    pool.source = np.array(["coconut_glacier"] * 4)
    pool.pid_of = {k: i for i, k in enumerate(pool.ik14)}
    pool.spec_pid = np.arange(4, dtype=np.int64)
    pool.spec_pol = np.ones(4, np.int8)
    pool.spec_prec = pool.mass + PP.PROTON
    pool.spec_off = np.r_[0, np.cumsum([len(peaks[i][0]) for i in range(4)])].astype(np.int64)
    pool.mz = np.concatenate([np.float32(peaks[i][0]) for i in range(4)])
    pool.it = np.concatenate([np.float32(peaks[i][1]) for i in range(4)])
    pool.has_spectrum = np.ones(4, bool)
    pool.spec_by_pid_order = np.arange(4)
    pool.spec_by_pid_start = np.arange(5)
    pool.blocks = {1: PP.PolarityBlock(pool, 1)}
    q = {"m": [{"ms2_mzs": [50.0, 77.0, 91.0], "ms2_normalized_intensities": [1.0, 0.5, 0.2], "precursor_mz": 152.0,
                "adduct": "[M+H]+"}]}
    out = PP.retrieve(pool, q, {"m": {"CCCCCCCCCCCCCC"}})
    keys = [r["parent_ik14"] for r in out["m"]]
    assert keys[0] == "AAAAAAAAAAAAAA" and "CCCCCCCCCCCCCC" not in keys  # shortlist excluded
    assert "DDDDDDDDDDDDDD" not in keys  # outside the 200 Da window (and no shared peaks)
    assert [r["rank"] for r in out["m"]] == list(range(1, len(keys) + 1))
    h = [r["score_hybrid"] for r in out["m"]]
    assert h == sorted(h, reverse=True)
    # Unusable spectra (null precursor, no peaks) are skipped, never raised; the answer is unchanged.
    bad = [{"ms2_mzs": None, "ms2_normalized_intensities": None, "precursor_mz": 152.0, "adduct": "[M+H]+"},
           {"ms2_mzs": [50.0], "ms2_normalized_intensities": [1.0], "precursor_mz": float("nan"), "adduct": "[M+H]+"},
           {"ms2_mzs": [50.0], "ms2_normalized_intensities": [1.0], "precursor_mz": None, "adduct": "[M+H]+"},
           {"ms2_mzs": [], "ms2_normalized_intensities": [], "precursor_mz": 152.0, "adduct": "[M+H]+"}]
    out2 = PP.retrieve(pool, {"m": q["m"] + bad, "only_bad": bad}, {"m": {"CCCCCCCCCCCCCC"}})
    assert out2["m"] == out["m"] and "only_bad" not in out2
    # A missing or unknown adduct is usable (the scorers infer it); retrieval reads it as a NaN mass and stays clean:
    # alone it finds no parent, beside a known adduct the molecule's mass comes from the known one.
    for a in (None, float("nan"), "[M+Xx]+"):
        r = {**q["m"][0], "adduct": a}
        assert PP.usable_spectrum(r)
        assert PP.retrieve(pool, {"m": [r]}, {}).get("m", []) == []
        mixed = PP.retrieve(pool, {"m": q["m"] + [r]}, {"m": {"CCCCCCCCCCCCCC"}})["m"]
        assert [x["parent_ik14"] for x in mixed][0] == "AAAAAAAAAAAAAA"
    # Chunking the query spectra (memory cap) leaves every score unchanged.
    old_cap, PP.MAX_QUERY_SPECTRA_PER_CALL = PP.MAX_QUERY_SPECTRA_PER_CALL, 1
    try:
        q3 = {"m": q["m"] * 3, "n": q["m"]}
        a3 = PP.retrieve(pool, q3, {})
    finally:
        PP.MAX_QUERY_SPECTRA_PER_CALL = old_cap
    assert a3 == PP.retrieve(pool, q3, {})


def test_a_failed_generator_drops_its_rows_only(tmp_path, monkeypatch):
    from pipeline.isomer_rank import deep_reach_stage as DRS
    import pipeline.c3_placer.live_twohop as LT

    def boom(*a, **k):
        raise RuntimeError("synthetic generator failure")

    monkeypatch.setattr(LT, "generate", boom)
    kw = _deep_reach_mock(tmp_path)
    cap: dict = {}
    ranked, mt, _ = DRS.apply_deep_reach_post_stage(**kw, capture=cap)
    n = 6
    common = dict(ranked_pre=kw["ranked"], ranked=ranked, mt=mt, capture=cap, molecules=["m1"], mol=np.zeros(n, np.int64),
                  keys=kw["keys"], col=kw["col"], s=kw["s"], short=None, library=np.zeros(n), formula_llr=np.zeros(n),
                  raw={"glacier": np.full(n, 0.5), "flare_v1": np.full(n, 0.1), "flare_v2": np.full(n, 0.2),
                       "iceberg": np.full(n, np.nan), "ranker": np.linspace(1, 0, n)},
                  spectra_path=_spectra(tmp_path), candidates_dir=None, mode_reference=None, mode_hide=None, keep=25,
                  scorer_kw={"virtual_scorer_fn": kw["virtual_scorer_fn"]}, processes=1, log=lambda *_: None)
    gens = {"twohop": {"enabled": True, "h2_checkpoint_file": "placer.pt"}}
    p_open = _ckpt_and_config(tmp_path, fail_open=True, generators=gens)
    _, _, info = LS.apply_c3_placer_post_stage(opts={"c3_placer_config": str(p_open)}, **common)
    assert "failed" not in info and info["episodes"] == 1  # the placer still ran, on the one-hop rows
    assert "synthetic generator failure" in info["generator_info"]["twohop"]["failed"]
    p_strict = _ckpt_and_config(tmp_path, fail_open=False, generators=gens)
    with pytest.raises(RuntimeError):
        LS.apply_c3_placer_post_stage(opts={"c3_placer_config": str(p_strict)}, **common)


def test_shipped_twohop_config_uses_ma1a_only_to_prerank_and_has_no_emulation():
    cfg = json.loads((ROOT / "pipeline/results/w16_c3_sub1_live/c3_placer_sub1_twohop.json").read_text())
    g = cfg["generators"]["twohop"]
    assert g["enabled"] and g["h2_checkpoint_file"].endswith("w15_ma1a_joint_rxn_ema.pt")
    assert "emulate_file" not in g and "debug_dir" not in cfg
    assert cfg["policy"]["mode"] == "rank23_strict"
    base = json.loads((ROOT / "pipeline/profiles/w15_0492_anacross.json").read_text())["options"]
    assert base["spectral_combiner_v2"].endswith("combiner_v2/combiner_v2.json")  # MA-1A stays out of combiner_v2


def test_policy_from_checkpoint_reads_the_deployment_policy_and_checks_pins(tmp_path):
    torch.manual_seed(0)
    mdl = M.C3Placer(M.PlacerConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64))
    ck = tmp_path / "placer.pt"
    dep = {"rank23_strict": {"policy": {"mode": "rank23_strict", "theta": 0.2, "gamma": 1.5, "kmax_top": 2}}}
    M.save_checkpoint(ck, mdl, {"deploy_policies": dep})
    pol = LS.policy_of({"from_checkpoint": "rank23_strict", "gamma": 1.5}, ck)
    assert pol.mode == "rank23_strict" and pol.gamma == 1.5
    with pytest.raises(ValueError, match="pins"):
        LS.policy_of({"from_checkpoint": "rank23_strict", "gamma": 0.75}, ck)
    with pytest.raises(ValueError, match="no deployment policy"):
        LS.policy_of({"from_checkpoint": "rank13_cal"}, ck)


SHIPPED = {"c3_placer_sub1_reach.json": ("rank23_strict", False), "c3_placer_sub1_reach_rank13.json": ("rank13_cal", False),
           "c3_placer_sub1_twohop.json": ("rank23_strict", True), "c3_placer_sub1_twohop_rank13.json": ("rank13_cal", True)}


@pytest.mark.parametrize("name", sorted(SHIPPED))
def test_every_shipped_config_reads_its_pinned_policy_from_the_checkpoint(name):
    rule, twohop = SHIPPED[name]
    p = ROOT / "pipeline/results/w16_c3_sub1_live" / name
    cfg = json.loads(p.read_text())
    assert not {"debug_dir", "emulate_file", "w13c1_spectra_file"} & set(cfg)
    assert all(not {"emulate_file", "debug_dir"} & set(g) for g in cfg.get("generators", {}).values())
    assert len(cfg["checkpoint_sha256"]) == 64 and cfg["policy"]["from_checkpoint"] == rule == cfg["policy"]["mode"]
    assert bool((cfg.get("generators") or {}).get("twohop", {}).get("enabled")) == twohop
    try:
        LS.resolve_file(cfg["checkpoint"], p.parent)
    except FileNotFoundError:
        pytest.skip("checkpoint not installed in this checkout's build/")
    c = LS.load_config(p)  # SHA, deployment policy and pins checked here
    assert c["policy"].mode == rule


def test_live_modules_never_read_a_name_after_deleting_it():
    """A name read after `del` in the same function raises only at run time, and fail-open hides it (a failed
    generator drops its rows). Check the live modules statically."""
    import ast

    bad = []
    for mod in ("live_stage", "live_twohop", "parent_pool", "gpu_score"):
        tree = ast.parse((ROOT / "pipeline" / "c3_placer" / f"{mod}.py").read_text())
        for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
            dels = [(t.id, d.lineno) for d in ast.walk(fn) if isinstance(d, ast.Delete)
                    for t in d.targets if isinstance(t, ast.Name)]
            for name, line in dels:
                stores = [n.lineno for n in ast.walk(fn) if isinstance(n, ast.Name) and n.id == name
                          and isinstance(n.ctx, ast.Store) and n.lineno > line]
                for n in ast.walk(fn):
                    if (isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load) and n.lineno > line
                            and not any(line < s <= n.lineno for s in stores)):
                        bad.append(f"{mod}.{fn.name}: {name} deleted at {line}, read at {n.lineno}")
    assert not bad, bad


def test_missing_adduct_spectra_reach_the_scorers(tmp_path):
    """The W13-C1 and MA-1A scorers infer a missing adduct (infer_missing_adduct=True), so the spectrum readers must
    keep such spectra (TIMS Bench `up_to_16` spectra have no adduct at all)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pipeline.c3_placer.gpu_score import load_query_spectra
    from pipeline.c3_placer.live_twohop import _spectra_records

    t = pa.table({"molecule_id": ["a", "b", "c", "d"],
                  "ms2_mzs": [[50.0, 77.0], [50.0], None, [60.0]],
                  "ms2_normalized_intensities": [[1.0, 0.5], [1.0], None, [1.0]],
                  "precursor_mz": [152.0, 153.0, 154.0, None], "adduct": [None, "[M+H]+", "[M+H]+", None],
                  "collision_energy_ev": [20.0, 20.0, 20.0, 20.0]})
    p = tmp_path / "s.parquet"
    pq.write_table(t, p)
    mids = ["a", "b", "c", "d"]
    assert sorted(load_query_spectra(p, mids)) == ["a", "b"]  # c: no peaks, d: no precursor
    assert sorted(_spectra_records(p, mids)) == ["a", "b"]
    up16 = ROOT / "build/w16_c3_sub1_live/dev_v1/A_noref/timsbench_plant_standards/spectra_up16.parquet"
    if up16.is_file():  # the real case: every adduct missing, every molecule kept
        n = pq.read_table(up16, columns=["molecule_id"]).column("molecule_id").unique().to_pylist()
        assert len(load_query_spectra(up16, n)) == len(n)
