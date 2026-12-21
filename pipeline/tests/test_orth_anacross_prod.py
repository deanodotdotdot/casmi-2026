"""F7-AnaCross production wiring: options, Kaggle bundling, the offline production scorer, the compact reference
metadata and the multi-checkpoint / S_conf scorer upgrades. Synthetic data only: a tiny in-memory reference, a tiny
structure table, random query spectra and tiny random checkpoints. No S_conf row, CASMI path or rank metric."""
from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

import pipeline.config as CFG
from pipeline.isomer_rank.reference import Reference
from pipeline.orth_anacross import build_ref_meta as BRM
from pipeline.orth_anacross import common as C
from pipeline.orth_anacross import prod_scorer as PS
from pipeline.orth_anacross import retrieval as R
from pipeline.orth_anacross import score_s_sel as SS
from pipeline.orth_anacross import scoring as SC
from pipeline.orth_anacross.model import AnaCross, AnaCrossConfig
from pipeline.paths import ROOT

SMALL = dict(d=64, n_heads=4, enc_layers=1, cross_layers=2, slate_layers=1, agg_heads=4, n_fourier=8, dropout=0.0)
ANACROSS_KEYS = ("anacross_checkpoints", "anacross_ref_structs", "anacross_ref_meta", "anacross_weight",
                 "anacross_blend_mode")

# molecule M1: one C8H10O group (with a stereo pair), one C7H8O singleton; M2: C8H10O isomers, no query spectrum
CANDS = [
    ("M1", "CCc1ccccc1O"), ("M1", "CCc1cccc(O)c1"), ("M1", "CCc1ccc(O)cc1"), ("M1", "Cc1ccc(O)c(C)c1"),
    ("M1", "C[C@H](O)c1ccccc1"), ("M1", "C[C@@H](O)c1ccccc1"), ("M1", "COc1ccc(C)cc1"), ("M1", "Cc1ccccc1O"),
    ("M1", "COc1ccccc1C"),  # not shortlisted
    ("M2", "CCc1ccc(O)cc1"), ("M2", "Cc1ccc(O)c(C)c1"), ("M2", "CCc1ccccc1O"),
]
NOT_SHORT = {8}
REFS = ["Oc1ccccc1", "Cc1ccc(O)cc1", "CCCc1ccc(O)cc1", "CCc1ccc(OC)cc1", "CC(O)c1ccc(C)cc1", "CCc1cccc(O)c1",
        "Cc1ccccc1O", "CC(=O)c1ccccc1", "OCc1ccccc1", "CCc1ccccc1", "CCc1ccc(O)c(C)c1", "Cc1ccc(O)cc1C"]
PROPYL = "CCCc1ccc(O)cc1"
ETHYL3 = "CCc1cccc(O)c1"


def _peaks(rng, prec: float, n: int = 12) -> tuple[list[float], list[float]]:
    mz = np.sort(rng.uniform(40.0, prec - 1.0, n))
    it = rng.uniform(0.05, 1.0, n)
    return mz.tolist(), (it / it.max()).tolist()


def _formula(smi: str) -> str:
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    return CalcMolFormula(Chem.MolFromSmiles(smi))


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> dict:
    """Reference (2 spectra for 4-propylphenol), structure table, query spectra, candidates, hide file, checkpoints."""
    d = tmp_path_factory.mktemp("anacross_prod")
    rng = np.random.default_rng(7)
    recs = [C.chem_record(s) for s in REFS]
    ref_rows, n_obs = [], 0
    for s, r in zip(REFS, recs):
        for j in range(2 if s == PROPYL else 1):
            mz, it = _peaks(rng, r["mass"] + 1.00728)
            ref_rows.append({"molecule_key": r["ik14"], "adduct": "[M+H]+", "observation_key": f"OBS{n_obs:017d}",
                             "precursor_mz": r["mass"] + 1.00728, "ms2_mzs": mz, "ms2_normalized_intensities": it})
            n_obs += 1
    ref_pq = d / "reference.parquet"
    pd.DataFrame(ref_rows).to_parquet(ref_pq, index=False)
    ref = Reference.from_parquet(ref_pq)
    meta = pd.DataFrame({"observation_key": [r["observation_key"] for r in ref_rows],
                         "ingest_lib": ["enveda-180" if i == 1 else "gnps" for i in range(len(ref_rows))],
                         "collision_energy_ev": [[20.0, 40.0] if i % 3 == 0 else ([30.0] if i % 3 == 1 else None)
                                                 for i in range(len(ref_rows))]})
    rs_tab = pd.DataFrame({"key": [r["ik14"] for r in recs], "smiles": [r["smiles"] for r in recs],
                           "ik14": [r["ik14"] for r in recs], "mass": [r["mass"] for r in recs],
                           "fp": [r["fp2"].tobytes() for r in recs]})
    rs_pq = d / "ref_structs_v1.parquet"
    rs_tab.to_parquet(rs_pq, index=False)
    arrays, _ = BRM.ref_meta_arrays(ref, meta)
    meta_npz = BRM.write_ref_meta(d / "ref_meta.npz", arrays)
    spec_rows = []
    for k in range(2):
        mz, it = _peaks(rng, 123.08)
        spec_rows.append({"molecule_id": "M1", "spectrum_id": f"s{k}", "ms2_mzs": mz, "ms2_normalized_intensities": it,
                          "adduct": "[M+H]+", "precursor_mz": 123.08, "ionization_mode": "positive",
                          "collision_energy_ev": 30.0})
    spectra = d / "spectra.parquet"
    pd.DataFrame(spec_rows).to_parquet(spectra, index=False)
    propyl_ik = recs[REFS.index(PROPYL)]["ik14"]
    hide = d / "hide.parquet"
    pd.DataFrame({"molecule_id": ["M1", "M1"],
                  "observation_key": [r["observation_key"] for r in ref_rows if r["molecule_key"] == propyl_ik]}
                 ).to_parquet(hide, index=False)
    ckpts = []
    for seed, head_scale in ((0, 1.0), (1, 1.0), (0, 3.0)):
        torch.manual_seed(seed)
        m = AnaCross(AnaCrossConfig(**SMALL)).eval()
        with torch.no_grad():
            m.head[-1].weight.mul_(head_scale)
            m.head[-1].bias.mul_(head_scale)
        p = d / f"ckpt_{seed}_{head_scale:g}.pt"
        torch.save({"config": m.cfg.to_dict(), "model": m.state_dict()}, p)
        ckpts.append(p)
    return {"dir": d, "ref": ref, "ref_pq": ref_pq, "meta": meta, "rs_pq": rs_pq, "meta_npz": meta_npz,
            "spectra": spectra, "hide": hide, "ckpts": ckpts, "propyl_ik": propyl_ik,
            "ethyl3_ik": recs[REFS.index(ETHYL3)]["ik14"]}


def _stage_inputs(cands=CANDS, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    molecules = ["M1", "M2"]
    mol = np.array([molecules.index(m) for m, _ in cands], np.int64)
    smiles = [s for _, s in cands]
    keys = np.array([(C.chem_record(s) or {}).get("ik14", "") for s in smiles], dtype=object)
    prior = rng.normal(size=len(cands))
    score = prior + rng.normal(size=len(cands))
    short = np.array([i for i in range(len(cands)) if i not in NOT_SHORT], np.int64)
    return {"molecules": molecules, "mol": mol, "rows": np.arange(len(cands), dtype=np.int64), "keys": keys,
            "col": {"formula_key": np.array([_formula(s) for s in smiles], dtype=object)}, "prior": prior,
            "score": score, "short": short, "n_mol": 2, "smiles": smiles}


def _run(world, inp, *, weight=1.0, mode="raw", ckpts=None, hide=None, cache=None, meta=True):
    opts = {"anacross_checkpoints": [str(p) for p in (ckpts or world["ckpts"][:1])], "anacross_weight": weight,
            "anacross_blend_mode": mode, "anacross_ref_structs": str(world["rs_pq"]),
            "anacross_ref_meta": str(world["meta_npz"]) if meta else None}
    smi = inp["smiles"]
    score_in = inp["score"].copy()
    out, info, secs = PS.apply_mode_anacross(
        opts=opts, mode_reference=world["ref"], mode_hide=hide, score=score_in, prior=inp["prior"], mol=inp["mol"],
        rows=inp["rows"], keys=inp["keys"], col=inp["col"], short=inp["short"], molecules=inp["molecules"],
        n_mol=inp["n_mol"], candidates=world["dir"], spectra=world["spectra"],
        smiles_loader=lambda _p, r: np.array([smi[i] for i in r], dtype=object), cache={} if cache is None else cache,
        threads=1, processes=1, device="cpu", log=lambda *_: None)
    assert np.array_equal(score_in, inp["score"]), "the input score must never be modified"
    return out, info


# ----------------------------------------------------------------------------- (a) options, validation, line budgets


def test_anacross_options_are_default_off_and_in_notebook_parity() -> None:
    spec = {k: CFG.SPEC_BY_KEY[k] for k in ANACROSS_KEYS}
    assert spec["anacross_checkpoints"].kind == "path_list" and spec["anacross_checkpoints"].default is None
    for k in ("anacross_checkpoints", "anacross_ref_structs", "anacross_ref_meta"):
        assert spec[k].kaggle_filename and spec[k].notebook_copy_tag == k and spec[k].category == "combiner"
    assert spec["anacross_weight"].default == 0.0 and spec["anacross_weight"].min_val == 0.0
    assert spec["anacross_weight"].max_val == 5.0
    assert spec["anacross_blend_mode"].choices == ("raw", "zscore") and spec["anacross_blend_mode"].default == "raw"
    assert {s.notebook_const for s in spec.values()} == {"ANACROSS_CHECKPOINTS", "ANACROSS_REF_STRUCTS",
                                                          "ANACROSS_REF_META", "ANACROSS_WEIGHT", "ANACROSS_BLEND_MODE"}
    tree = ast.parse((ROOT / "pipeline" / "deploy" / "notebook.py").read_text())
    consts = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) for t in n.targets
              if isinstance(t, ast.Name) and t.id.startswith("ANACROSS_")}
    assert consts == {s.notebook_const: s.default for s in spec.values()}
    base = CFG.PipelineConfig()
    assert all(not CFG.value_changed(getattr(base, k), CFG.SPEC_BY_KEY[k].default) for k in ANACROSS_KEYS)
    assert not any(k in base.to_stage_kwargs() for k in ANACROSS_KEYS)


@pytest.mark.parametrize("bad", [
    {"anacross_weight": 0.5},
    {"anacross_weight": 0.5, "anacross_checkpoints": ["a.pt"]},
    {"anacross_weight": 0.5, "anacross_ref_structs": "rs.parquet"},
    {"anacross_ref_structs": "rs.parquet"},
    {"anacross_ref_meta": "m.npz"},
    {"anacross_blend_mode": "zscore"},
    {"anacross_checkpoints": ["a.pt"], "anacross_weight": -0.1},
    {"anacross_checkpoints": ["a.pt"], "anacross_weight": 6.0},
    {"anacross_checkpoints": ["a.pt"], "anacross_blend_mode": "rank"},
])
def test_anacross_validation_rejects(bad) -> None:
    with pytest.raises(ValueError):
        CFG.PipelineConfig.from_dict(bad).validate(resolve_paths=False)


def test_anacross_validation_accepts_full_stack() -> None:
    ok = CFG.PipelineConfig.from_dict({"anacross_checkpoints": ["a.pt", "b.pt"], "anacross_ref_structs": "rs.parquet",
                                       "anacross_ref_meta": "ref_meta.npz", "anacross_weight": 0.5,
                                       "anacross_blend_mode": "zscore"}).validate(resolve_paths=False)
    assert ok.anacross_checkpoints == ["a.pt", "b.pt"] and ok.anacross_weight == 0.5
    kw = ok.to_stage_kwargs()
    assert kw["anacross_weight"] == 0.5 and kw["anacross_blend_mode"] == "zscore"


def test_line_budgets_and_stage_untouched() -> None:
    assert len((ROOT / "pipeline" / "config.py").read_text().splitlines()) < 1000
    stage = (ROOT / "pipeline" / "isomer_rank" / "stage.py").read_text()
    assert len(stage.splitlines()) <= 900 and "anacross" not in stage
    if subprocess.run(["git", "--no-optional-locks", "rev-parse", "--verify", "-q", "main"], cwd=ROOT,
                      capture_output=True).returncode == 0:
        diff = subprocess.run(["git", "--no-optional-locks", "diff", "main", "--", "pipeline/isomer_rank/stage.py"],
                              cwd=ROOT, capture_output=True, text=True)
        assert diff.returncode == 0 and diff.stdout == ""


def test_fusion_hook_order_and_gate() -> None:
    src = (ROOT / "pipeline" / "isomer_rank" / "fusion.py").read_text()
    body = src[src.index("def finalize_and_write_mode("):]
    i_gap = body.index('mode_timing["extlib_gapfill"]')
    i_hook = body.index("apply_mode_anacross(")
    i_meta = body.index("apply_meta_reranker(")
    i_bdn = body.index("apply_batch_delta_net_post_stage(")
    i_ord = body.index("order_and_cut(")
    assert i_gap < i_hook < i_meta < i_bdn < i_ord
    assert ('if opts.get("anacross_checkpoints") and float(opts.get("anacross_weight") or 0.0) > 0.0 and '
            'mode_reference is not None:') in body
    assert 'record["input"]["anacross"] = anacross_info' in body


@pytest.mark.slow
def test_production_modules_import_nothing_from_results() -> None:
    probe = (f"import sys; sys.path.insert(0, {str(ROOT)!r}); import pipeline.orth_anacross.prod_scorer, "
             "pipeline.orth_anacross.build_ref_meta, pipeline.isomer_rank.fusion; "
             "bad = [m for m in sys.modules if m.startswith('pipeline.results')]; assert not bad, bad; print('ok')")
    res = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True)
    assert res.returncode == 0 and res.stdout.strip() == "ok", res.stderr
    for f in sorted((ROOT / "pipeline" / "orth_anacross").glob("*.py")):
        t = f.read_text()
        assert "allow_pickle=True" not in t and "import pickle" not in t and "joblib" not in t, f
        assert "/home/" not in t or f.name == "pack_builder.py", f  # the training pack builder's input pack only


# ----------------------------------------------------------------------------- (b) Kaggle notebook and ranker bundle


def _kaggle_upload():
    spec = importlib.util.spec_from_file_location("_anacross_kaggle_upload", ROOT / "pipeline" / "deploy" / "kaggle_upload.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_notebook_roundtrip_of_anacross_stack(tmp_path: Path) -> None:
    K = _kaggle_upload()
    pcfg = CFG.PipelineConfig.from_dict({"anacross_checkpoints": ["anacross_s1.pt", "anacross_s2.pt"],
                                         "anacross_ref_structs": "ref_structs_v1.parquet",
                                         "anacross_ref_meta": "ref_meta.npz", "anacross_weight": 0.4,
                                         "anacross_blend_mode": "zscore"}, kaggle_mode=True)
    stack = pcfg.to_stack_options()
    assert set(stack) == set(ANACROSS_KEYS)
    src = K.notebook_source(None, stack_options=stack)
    ns: dict = {}
    exec(compile(src, "<anacross-notebook>", "exec"), ns)
    assert ns["ANACROSS_CHECKPOINTS"] == ["anacross_s1.pt", "anacross_s2.pt"] and ns["ANACROSS_WEIGHT"] == 0.4
    out = ns["stack_options"](one_fn=lambda n: Path("/kaggle/input/x") / n,
                              copy_fn=lambda s, tag: Path("/tmp/t") / tag / Path(s).name)
    assert [Path(p).name for p in out["anacross_checkpoints"]] == ["anacross_s1.pt", "anacross_s2.pt"]
    assert Path(out["anacross_ref_structs"]).name == "ref_structs_v1.parquet"
    assert Path(out["anacross_ref_meta"]).name == "ref_meta.npz"
    assert out["anacross_weight"] == 0.4 and out["anacross_blend_mode"] == "zscore"
    assert set(K.ANACROSS_FILE_OPTIONS) <= set(ANACROSS_KEYS)


def test_ranker_dir_bundles_anacross_files(tmp_path: Path, monkeypatch) -> None:
    K = _kaggle_upload()
    rsrc = tmp_path / "rsrc"
    rsrc.mkdir()
    ck = rsrc / K.checkpoint_name()
    ck.write_bytes(b"ranker")
    (rsrc / K.record_name(K.checkpoint_name())).write_text(json.dumps({"copy": {"sha256": K.sha256(ck)}}))
    wheel = tmp_path / "rdkit-2026.3.3-cp312-cp312-manylinux_2_28_x86_64.whl"
    wheel.write_bytes(b"whl")
    files = {}
    for name in ("anacross_s1.pt", "anacross_s2.pt", "ref_structs_v1.parquet", "ref_meta.npz"):
        files[name] = tmp_path / "src" / name
        files[name].parent.mkdir(exist_ok=True)
        files[name].write_bytes(name.encode())
    monkeypatch.setattr(K, "RANKER", rsrc)
    monkeypatch.setattr(K, "RANKER_DATASET", tmp_path / "rout")
    monkeypatch.setattr(K, "wheels", lambda: [wheel])
    monkeypatch.setattr(K, "git_commit", lambda: "abc123")
    pcfg = CFG.PipelineConfig.from_dict({"anacross_checkpoints": [str(files["anacross_s1.pt"]), str(files["anacross_s2.pt"])],
                                         "anacross_ref_structs": str(files["ref_structs_v1.parquet"]),
                                         "anacross_ref_meta": str(files["ref_meta.npz"]), "anacross_weight": 0.3})
    specs = K.anacross_bundle_files(pcfg)
    assert len(specs) == 4
    out = K.ranker_dir(weights="ranker", omit_legacy_glacier=False, anacross_files=specs)
    man = json.loads((out / "ranker_manifest.json").read_text())
    for name, src in files.items():
        assert man["files"][name]["sha256"] == K.sha256(src)
        assert (out / name).is_file() and not (out / name).is_symlink()
    with pytest.raises(SystemExit):
        K.ranker_dir(weights="ranker", anacross_files=[f"{files['ref_meta.npz']}:{K.checkpoint_name()}"])
    with pytest.raises(SystemExit):
        K.ranker_dir(weights="ranker", anacross_files=[str(tmp_path / "missing.pt")])
    src = (ROOT / "pipeline" / "deploy" / "kaggle_upload.py").read_text()
    assert "any(k in active_stack for k in ANACROSS_FILE_OPTIONS)" in src


RUNTIME_MODULES = ("__init__", "common", "physics", "model", "slates", "scoring", "retrieval", "contexts", "train",
                   "prod_scorer")


def test_code_zip_holds_the_runtime_modules(tmp_path: Path, monkeypatch) -> None:
    K = _kaggle_upload()
    monkeypatch.setattr(K, "CODE", tmp_path / "code")
    monkeypatch.setattr(K, "git_commit", lambda: "abc123")
    names = set(json.loads((K.code_dir() / "code.json").read_text())["files"])
    for m in RUNTIME_MODULES:
        assert f"pipeline/orth_anacross/{m}.py" in names
    assert "pipeline/evaluation/orthogonal_scorecard.py" in names  # retrieval.Manifest's base class
    assert "pipeline/profiles/w15_0492_anacross.json" in names
    assert "pipeline/profiles/w15_0492_cv2_oof_anacross.json" in names
    assert not any(n.startswith(("pipeline/results/", "pipeline/tests/")) for n in names)


def test_w15_0492_cv2_oof_anacross_profile() -> None:
    """Combined clean stack: w15_ma1a_cv2_anacross_0492 with nested-OOF combiner_v2_ma1a_oof_h0.json."""
    from pipeline.isomer_rank import spectral_combiner_v2 as scv2

    prof = json.loads((ROOT / "pipeline" / "profiles" / "w15_0492_cv2_oof_anacross.json").read_text())
    base = json.loads((ROOT / "pipeline" / "profiles" / "w15_ma1a_cv2_anacross_0492.json").read_text())
    diff = {k for k in set(prof["options"]) | set(base["options"])
            if prof["options"].get(k) != base["options"].get(k)}
    assert diff == {"spectral_combiner_v2"}
    assert "flare_checkpoint" not in prof["options"]
    assert "w13c1_cond_weight_mode" not in prof["options"] and "w13c1_weight_pubchem" not in prof["options"]
    assert not any(k.startswith("t35_") for k in prof["options"])
    cfg_path = ROOT / "pipeline" / "results" / "orth_anacross" / "combiner_v2_ma1a_oof_h0.json"
    cfg, _ = scv2.load_config(cfg_path)
    assert cfg["channels"] == ["ranker", "glacier", "flare_v2", "subformula_ranker"]
    assert abs(sum(cfg["global_weights"].values()) - 1.0) < 1e-9
    names = ["anacross_seed1.pt", "anacross_seed2.pt"]
    for km in (False, True):
        c = CFG.PipelineConfig.from_profile("w15_0492_cv2_oof_anacross", kaggle_mode=km)
        assert [Path(x).name for x in c.anacross_checkpoints] == names
        assert Path(c.spectral_combiner_v2).name == "combiner_v2_ma1a_oof_h0.json"
        assert c.anacross_weight == 0.25 and c.anacross_blend_mode == "raw"
        assert c.flare_checkpoint is None and c.subformula_ranker_weight == 0.0 and c.subformula_ranker_h1_frac == 0.0
        assert Path(c.subformula_ranker_file).name == "w15_ma1a_joint_rxn_ema.pt"
        if km:
            assert c.anacross_checkpoints == names and c.anacross_ref_meta == "ref_meta.npz"


def test_w15_0492_anacross_profile() -> None:
    """The production profile: the clean 0.492 base plus the 2-seed AnaCross stack at w=0.25 (raw)."""
    prof = json.loads((ROOT / "pipeline" / "profiles" / "w15_0492_anacross.json").read_text())
    base = json.loads((ROOT / "pipeline" / "profiles" /
                       "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1.json").read_text())
    diff = {k for k in set(prof["options"]) | set(base["options"])
            if prof["options"].get(k) != base["options"].get(k)}
    assert diff == {"subformula_ranker_file", *ANACROSS_KEYS}
    assert prof["options"]["subformula_ranker_file"] == "$INPUTS/w13c1_subformula_v2/w13c1_subformula_v2_last.pt"
    assert not any(k.startswith(("w13c1_", "t35_")) for k in prof["options"])  # no T08, no T35
    names = ["anacross_seed1.pt", "anacross_seed2.pt"]
    for km in (False, True):
        c = CFG.PipelineConfig.from_profile("w15_0492_anacross", kaggle_mode=km)
        assert [Path(x).name for x in c.anacross_checkpoints] == names
        assert Path(c.anacross_ref_structs).name == "ref_structs_v1.parquet"
        assert Path(c.anacross_ref_meta).name == "ref_meta.npz"
        assert c.anacross_weight == 0.25 and c.anacross_blend_mode == "raw"
        assert Path(c.subformula_ranker_file).name == "w13c1_subformula_v2_last.pt"
        if km:  # Kaggle: bare file names that the notebook resolves in the ranker dataset
            assert c.anacross_checkpoints == names and c.anacross_ref_meta == "ref_meta.npz"
    stack = CFG.PipelineConfig.from_profile("w15_0492_anacross", kaggle_mode=True).to_stack_options()
    assert {k: stack.get(k, "raw" if k == "anacross_blend_mode" else None) for k in ANACROSS_KEYS} == {
        "anacross_checkpoints": names, "anacross_ref_structs": "ref_structs_v1.parquet",
        "anacross_ref_meta": "ref_meta.npz", "anacross_weight": 0.25, "anacross_blend_mode": "raw"}  # raw: the default


def test_anacross_bundle_refuses_missing_files(tmp_path: Path) -> None:
    K = _kaggle_upload()
    ok = tmp_path / "a.pt"
    ok.write_bytes(b"x")
    pcfg = CFG.PipelineConfig.from_dict({"anacross_checkpoints": [str(ok), str(tmp_path / "missing.pt")],
                                         "anacross_ref_structs": str(ok), "anacross_weight": 0.25})
    with pytest.raises(SystemExit, match="missing.pt"):
        K.anacross_bundle_files(pcfg)


DRIVER = r"""
import json, sys
from pathlib import Path
code, data, out = map(Path, sys.argv[1:4])
sys.path.insert(0, str(code))
import numpy as np
from pipeline.isomer_rank.reference import Reference
from pipeline.orth_anacross import prod_scorer as PS
import torch
torch.set_num_threads(1)
cfg = json.loads((data / "cfg.json").read_text())
z = np.load(data / "inp.npz", allow_pickle=False)
smi = [str(s) for s in z["smiles"]]
res, info, _ = PS.apply_mode_anacross(
    opts=cfg["opts"], mode_reference=Reference.from_parquet(cfg["ref_pq"]), mode_hide=None, score=z["score"].copy(),
    prior=z["prior"], mol=z["mol"], rows=z["rows"], keys=z["keys"].astype(object),
    col={"formula_key": z["formula"].astype(object)}, short=z["short"], molecules=cfg["molecules"], n_mol=cfg["n_mol"],
    candidates=Path(cfg["candidates"]), spectra=Path(cfg["spectra"]),
    smiles_loader=lambda _p, r: np.array([smi[i] for i in r], dtype=object), cache={}, threads=1, processes=1,
    device="cpu", log=lambda *_: None)
mods = {n: getattr(m, "__file__", None) for n, m in list(sys.modules.items()) if n == "pipeline" or n.startswith("pipeline.")}
np.save(out / "score.npy", res)
(out / "mods.json").write_text(json.dumps({"modules": mods, "blend": info["blend"]}))
"""


@pytest.mark.slow
def test_prod_scorer_runs_from_an_isolated_code_zip(world, tmp_path: Path, monkeypatch) -> None:
    """The Kaggle notebook imports the pipeline from code.zip alone: the production scorer must run from an extracted
    code.zip (no repository on sys.path, `python -I`), import every pipeline module from there, import nothing from
    pipeline.results, and give the in-process result."""
    import zipfile

    K = _kaggle_upload()
    monkeypatch.setattr(K, "CODE", tmp_path / "code")
    monkeypatch.setattr(K, "git_commit", lambda: "abc123")
    code = tmp_path / "extracted"
    with zipfile.ZipFile(K.code_dir() / "code.zip") as zf:
        zf.extractall(code)
    inp = _stage_inputs()
    ckpts = world["ckpts"][:2]
    expected, _ = _run(world, inp, weight=0.25, ckpts=ckpts)
    data = tmp_path / "data"
    data.mkdir()
    np.savez(data / "inp.npz", score=inp["score"], prior=inp["prior"], mol=inp["mol"], rows=inp["rows"],
             keys=np.array(inp["keys"], dtype=str), formula=np.array(inp["col"]["formula_key"], dtype=str),
             short=inp["short"], smiles=np.array(inp["smiles"], dtype=str))
    opts = {"anacross_checkpoints": [str(p) for p in ckpts], "anacross_weight": 0.25, "anacross_blend_mode": "raw",
            "anacross_ref_structs": str(world["rs_pq"]), "anacross_ref_meta": str(world["meta_npz"])}
    (data / "cfg.json").write_text(json.dumps({"opts": opts, "ref_pq": str(world["ref_pq"]), "molecules": inp["molecules"],
                                               "n_mol": inp["n_mol"], "candidates": str(world["dir"]),
                                               "spectra": str(world["spectra"])}))
    drv = tmp_path / "driver"
    drv.mkdir()
    (drv / "run.py").write_text(DRIVER)
    out = tmp_path / "out"
    out.mkdir()
    import os

    env = {**os.environ, **{k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")}}
    r = subprocess.run([sys.executable, "-I", str(drv / "run.py"), str(code), str(data), str(out)], cwd=tmp_path,
                       capture_output=True, text=True, timeout=600, env=env)  # one thread: no load on parallel tests
    assert r.returncode == 0, r.stderr[-4000:]
    got = json.loads((out / "mods.json").read_text())
    mods = got["modules"]
    assert "pipeline.orth_anacross.prod_scorer" in mods and "pipeline.orth_anacross.retrieval" in mods
    assert not any(n.startswith("pipeline.results") for n in mods)
    for n, f in mods.items():
        assert f is None or Path(f).resolve().is_relative_to(code.resolve()), f"{n} imported from {f}, not code.zip"
    assert got["blend"]["molecules_blended"] == 1
    np.testing.assert_allclose(np.load(out / "score.npy"), expected, rtol=0, atol=1e-6)  # float32 model, own threads


# ----------------------------------------------------------------------------- (c) the production scorer


def test_weight_zero_is_bit_exact(world) -> None:
    inp = _stage_inputs()
    out, info = _run(world, inp, weight=0.0)
    assert np.array_equal(out, inp["score"]) and out is not inp["score"] and "skipped" in info
    sb = np.random.default_rng(0).normal(size=9)
    new, st = PS.blend(sb, np.random.default_rng(1).normal(size=9), np.zeros(9, np.int64), 0.0)
    assert np.array_equal(new, sb) and st["molecules_blended"] == 0


@pytest.mark.parametrize("mode", ["raw", "zscore"])
def test_variance_lock_and_no_prior_shrinkage(world, mode) -> None:
    inp = _stage_inputs()
    out, info = _run(world, inp, weight=1.5, mode=mode)
    short, mol, prior = inp["short"], inp["mol"], inp["prior"]
    rest = np.setdiff1d(np.arange(len(out)), short)
    assert np.array_equal(out[rest], inp["score"][rest]), "non-shortlisted rows must be untouched"
    b = info["blend"]
    assert b["molecules_blended"] == 1 and info["counts"]["contexts"] == 1 and info["counts"]["jobs"] > 0
    assert abs(b["mean_std_ratio"] - 1.0) < 1e-9 and b["max_abs_std_ratio_err"] < 1e-9
    i1 = short[mol[short] == 0]
    sp_old, sp_new = inp["score"][i1] - prior[i1], out[i1] - prior[i1]
    assert f"{np.std(sp_new) / np.std(sp_old):.6f}" == "1.000000"
    assert abs(np.mean(sp_new) - np.mean(sp_old)) < 1e-12 and not np.allclose(sp_new, sp_old)
    i2 = short[mol[short] == 1]  # M2 has no query spectrum: abstains exactly
    assert np.array_equal(out[i2], inp["score"][i2])
    singleton = [i for i in i1 if inp["col"]["formula_key"][i] == "C7H8O"]
    assert singleton and info["counts"]["singleton_groups"] >= 1
    assert np.array_equal(out[singleton], inp["score"][singleton]), "an abstaining singleton row must stay exact"
    assert b["rows_covered"] == 7 and b["rows_changed"] >= 2  # the C8H10O group: 7 rows, 6 stereo-free nodes
    assert info["ensemble"]["n_checkpoints"] == 1 and info["hide"]["path"] is None
    json.dumps(info)  # telemetry is plain JSON


def test_stereo_free_invariance(world) -> None:
    inp = _stage_inputs()
    cache: dict = {}
    _run(world, inp, cache=cache)
    flat = [(m, C.strip_smiles(s)) for m, s in CANDS]
    out_a, info_a = _run(world, inp, weight=2.0, cache=cache)
    inp_b = _stage_inputs(cands=flat)
    out_b, info_b = _run(world, inp_b, weight=2.0)
    np.testing.assert_allclose(out_a, out_b, rtol=0, atol=1e-9)
    assert info_a["counts"]["contexts"] == info_b["counts"]["contexts"]
    assert not np.allclose(out_a, inp["score"])
    c = cache[PS.CACHE_KEY]
    short = inp["short"]
    ctx = PS.build_contexts(ref_side=c["reference_side"], cand_chem=c["cand_chem"],
                            smiles_short=np.array([inp["smiles"][i] for i in short], dtype=object), short=short,
                            mol=inp["mol"], keys_short=inp["keys"][short], formula_short=inp["col"]["formula_key"][short],
                            molecules=inp["molecules"], qspecs_of=c["query"], hides={}, n_proc=1)
    rn = ctx["row_node"]
    assert rn[4] == rn[5] >= 0  # (R)- and (S)-1-phenylethanol: one stereo-free node, so one potential
    pot, covered = PS.row_potentials(ctx, None, len(short))
    assert np.array_equal(pot, np.zeros(len(short))) and not covered.any()


def test_cross_set_exclusion_and_mode_hide(world) -> None:
    inp = _stage_inputs()
    cache: dict = {}
    _run(world, inp, cache=cache)  # warm caches
    c = cache[PS.CACHE_KEY]
    ref_side = c["reference_side"]
    rs = ref_side["rs"]
    q = PS.read_query_spectra(c, world["spectra"], inp["molecules"])
    short = inp["short"]
    smiles_short = np.array([inp["smiles"][i] for i in short], dtype=object)

    def contexts(hides):
        return PS.build_contexts(ref_side=ref_side, cand_chem=c["cand_chem"], smiles_short=smiles_short, short=short,
                                 mol=inp["mol"], keys_short=inp["keys"][short], formula_short=inp["col"]["formula_key"][short],
                                 molecules=inp["molecules"], qspecs_of=q, hides=hides, n_proc=1)

    def relative_rows(ctx):
        B = ctx["B"]
        rels = {r for ci in ctx["ctx_rows"] for cr in B.contexts[ci]["cand_rows"] for r in B.cand_rows[cr][1]}
        return {int(B.rel_rows[r][0]) for r in rels}

    ethyl3 = int(rs.row[world["ethyl3_ik"]])
    propyl = int(rs.row[world["propyl_ik"]])
    ctx = contexts({})
    seen = relative_rows(ctx)
    assert ethyl3 not in seen, "a shortlisted candidate of the molecule must never be a relative"
    shortlist_names = {str(k) for k in inp["keys"][short[inp["mol"][short] == 0]]}
    assert not ({str(rs.keys[r]) for r in seen} & shortlist_names)
    B = ctx["B"]
    nodes = B.contexts[next(iter(ctx["ctx_rows"]))]["nodes"]
    free_rows, _ = B._search(nodes, frozenset())
    assert ethyl3 in set(free_rows[free_rows >= 0].tolist()), "without the exclusion it would be a relative"
    assert propyl in seen
    hides, info = PS.read_hides(c, world["hide"], world["ref"], inp["molecules"])
    assert info["spectra_hidden"] == 2 and len(hides["M1"]) == 2
    assert propyl not in relative_rows(contexts(hides)), "a relative whose spectra are all hidden must drop out"
    out_h, info_h = _run(world, inp, hide=world["hide"], cache=cache)
    out_n, _ = _run(world, inp, hide=None, cache=cache)
    assert info_h["hide"]["spectra_hidden"] == 2 and not np.array_equal(out_h, out_n)


def test_spread_ratio_calibration() -> None:
    rng = np.random.default_rng(0)
    z1 = rng.normal(size=(50, 8)).astype(np.float32)
    z1[:, 6:] = np.nan
    z1[:, :6] -= np.nanmean(z1[:, :6], 1, keepdims=True)
    zb = np.zeros((40, 8), np.float32)
    z, b, info = SC.ensemble_z([z1, 1.2 * z1], 40, [zb, zb])
    assert not info["calibrated"] and info["scales"] == [1.0, 1.0]
    np.testing.assert_allclose(z[:, :6], 1.1 * z1[:, :6], rtol=1e-6)
    z, b, info = SC.ensemble_z([z1, 3.0 * z1], 40, [zb, zb])
    assert info["calibrated"] and abs(info["spread_ratio"] - 3.0) < 1e-5
    s1, s2 = info["ckpt_stds"]
    assert abs(info["scales"][0] * s1 - info["scales"][1] * s2) < 1e-6  # equal spreads after rescaling
    np.testing.assert_allclose(z[:, :6], 2.0 * z1[:, :6], rtol=1e-5)
    assert np.isnan(z[:, 6:]).all() and np.array_equal(b, zb) and np.all(b == 0.0)
    np.testing.assert_allclose(np.nansum(z, 1), 0.0, atol=1e-5)
    z, _, info = SC.ensemble_z([z1])
    assert np.array_equal(z, z1, equal_nan=True) and not info["calibrated"]


def test_two_checkpoints_with_different_spreads_are_calibrated(world) -> None:
    inp = _stage_inputs()
    _, info = _run(world, inp, ckpts=[world["ckpts"][0], world["ckpts"][2]])
    ens = info["ensemble"]
    assert ens["n_checkpoints"] == 2 and ens["calibrated"] and ens["spread_ratio"] > 1.25
    _, info2 = _run(world, inp, ckpts=world["ckpts"][:2])
    assert info2["ensemble"]["n_checkpoints"] == 2 and len(info2["checkpoints"]) == 2
    assert all(len(c["sha256"]) == 64 for c in info2["checkpoints"])
    assert abs(info2["blend"]["mean_std_ratio"] - 1.0) < 1e-9


# ----------------------------------------------------------------------------- (d) compact reference metadata


def test_ref_meta_roundtrip_matches_the_cleaned_table(world) -> None:
    ref, meta = world["ref"], world["meta"]
    a = R.RefSpectra(ref, meta, log=lambda *_: None)
    b = R.RefSpectra(ref, ref_meta_npz=world["meta_npz"], log=lambda *_: None)
    for k in R.REF_META_ARRAYS:
        assert np.array_equal(getattr(a, k), getattr(b, k)), k
    assert b.is_e180.sum() == 1 and b.ce_known.sum() > 0 and (b.ce_kind == 2).any()
    with open(world["meta_npz"], "rb") as fh:
        z = np.load(fh, allow_pickle=False)
        assert set(z.files) >= {"is_e180", "ce_kind", "ce_val", "ce_known", "n_ref", "obs_keys_sha256"}
        assert z["is_e180"].dtype == bool and z["ce_kind"].dtype == np.int8 and z["ce_val"].dtype == np.float32
        assert z["n_ref"].dtype == np.int64 and int(z["n_ref"][0]) == ref.n
        mapping = {k: z[k] for k in z.files}
    c = R.RefSpectra(ref, ref_meta_npz=mapping, log=lambda *_: None)
    assert np.array_equal(c.ce_val, a.ce_val)
    with pytest.raises(ValueError):
        R.RefSpectra(ref, meta, ref_meta_npz=mapping)
    bad = dict(mapping, obs_keys_sha256=np.array(["0" * 64]))
    with pytest.raises(ValueError):
        R.RefSpectra(ref, ref_meta_npz=bad)


def test_ref_meta_aligns_onto_extra_reference_rows(world, tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    rows = []
    for i, smi in enumerate(["CCCCc1ccc(O)cc1", "Oc1ccccc1"]):  # a new key, and an extra spectrum of an existing key
        r = C.chem_record(smi)
        mz, it = _peaks(rng, r["mass"] + 1.00728)
        rows.append({"molecule_key": r["ik14"], "adduct": "[M+H]+", "observation_key": f"XTR{i:017d}",
                     "precursor_mz": r["mass"] + 1.00728, "ms2_mzs": mz, "ms2_normalized_intensities": it})
    extra = tmp_path / "extra.parquet"
    pd.DataFrame(rows).to_parquet(extra, index=False)
    ref2 = world["ref"].with_extra_parquet(extra)
    assert ref2.n == world["ref"].n + 2
    full = R.RefSpectra(ref2, world["meta"], log=lambda *_: None)  # the cleaned table knows only the base spectra
    comp = R.RefSpectra(ref2, ref_meta_npz=world["meta_npz"], log=lambda *_: None)
    for k in R.REF_META_ARRAYS:
        assert np.array_equal(getattr(full, k), getattr(comp, k)), k
    ex = ref2.spectra_of_observation_keys([r["observation_key"] for r in rows])
    assert (ex >= 0).all() and not comp.is_e180[ex].any() and not comp.ce_known[ex].any()
    assert comp.meta_info["extra_spectra"] == 2


def test_build_ref_meta_cli(world, tmp_path: Path) -> None:
    from pipeline.isomer_rank import reference as REF

    t = pd.read_parquet(world["ref_pq"])
    smi = {C.chem_record(s)["ik14"]: s for s in REFS}
    t["normalized_smiles"] = t["molecule_key"].map(smi)
    table = tmp_path / "reference_table.parquet"
    t.to_parquet(table, index=False)
    ref_dir = tmp_path / "refdir"
    REF.build(table=table, out=ref_dir, key_check=0, processes=1, log=lambda *_: None)
    combined = tmp_path / "combined.parquet"
    world["meta"].to_parquet(combined, index=False)
    out = tmp_path / "ref_meta.npz"
    assert BRM.main(["--reference", str(ref_dir), "--combined", str(combined), "--out", str(out)]) == 0
    ref = Reference(ref_dir)
    rsp = R.RefSpectra(ref, ref_meta_npz=out, log=lambda *_: None)
    assert rsp.is_e180.sum() == 1 and json.loads(out.with_suffix(".json").read_text())["n_ref"] == ref.n
    full = R.RefSpectra(ref, world["meta"], log=lambda *_: None)
    for k in R.REF_META_ARRAYS:
        assert np.array_equal(getattr(full, k), getattr(rsp, k)), k


# ----------------------------------------------------------------------------- (e) S_conf and multi-checkpoint scorer


class _FakeU:
    def __init__(self, population: str) -> None:
        self.population = population
        self.provenance = {"n_external_check_rows_loaded": 0}
        self.n_molecules = 3
        self.restricted_to = None

    def restrict(self, population: str) -> "_FakeU":
        u = _FakeU(population)
        u.restricted_to = population
        return u


def test_population_conf_loads_all_then_restricts(monkeypatch) -> None:
    calls = []

    def fake_load(**kw):
        calls.append(kw)
        return _FakeU(kw["population"])

    monkeypatch.setattr(SS.OS, "load_dev04_universe", fake_load)
    U = SS.load_universe(None, None, "conf")
    assert calls[-1]["population"] == "all" and calls[-1]["exclude_inspected"] is True
    assert U.population == "conf" and U.restricted_to == "conf"
    U = SS.load_universe(None, None, "sel")
    assert calls[-1]["population"] == "sel" and U.population == "sel" and U.restricted_to is None
    with pytest.raises(ValueError):
        SS.load_universe(None, None, "all")
    assert SS.out_name("sel", "scores.parquet") == "s_sel_scores.parquet"
    assert SS.out_name("conf", "scorecard.json") == "s_conf_scorecard.json"
    a = SS.build_argparser().parse_args(["--ckpt", "a.pt", "--out-dir", "o", "--population", "conf",
                                         "--extra-ckpt", "b.pt", "--extra-ckpt", "c.pt"])
    assert a.population == "conf" and [p.name for p in SS.checkpoints(a)] == ["a.pt", "b.pt", "c.pt"]
    assert SS.build_argparser().parse_args(["--ckpt", "a", "--out-dir", "o"]).population == "sel"


def _layout(n_jobs: int = 30, k: int = 4, n_real: int = 20, seed: int = 1):
    """A synthetic job layout with padding, and z values finite exactly at its valid slots."""
    rng = np.random.default_rng(seed)
    ju = rng.integers(0, 50, size=(n_jobs, k)).astype(np.int64)
    ju[::3, -1] = -1
    valid = ju >= 0
    z = rng.normal(size=(n_jobs, k)).astype(np.float32)
    z = np.where(valid, z - np.where(valid, z, 0).sum(1, keepdims=True) / valid.sum(1, keepdims=True), np.nan)
    zb = np.where(valid[:n_real], 0.0, np.nan).astype(np.float32)
    uq, uc = np.arange(50, dtype=np.int64), np.arange(50, dtype=np.int64)[::-1].copy()
    return ju, z.astype(np.float32), zb, uq, uc


def _save_z(path: Path, z, zb, digest: str | None, population: str | None = "sel") -> Path:
    extra = {} if digest is None else {"bundle_digest": np.array([digest])}
    if population is not None and digest is not None:
        extra["population"] = np.array([population])
    np.savez_compressed(path, z_out=z, z_blind=zb, blind_max_abs=np.array([0.0]), **extra)
    return path


def _dummy_stores(seed: int = 0):
    from pipeline.orth_anacross.train import Stores
    rng = np.random.default_rng(seed)
    return Stores(
        q={"mz": rng.uniform(50, 300, (4, 8)).astype(np.float32)},
        rspec={"mz": rng.uniform(50, 300, (3, 8)).astype(np.float32)},
        rel={"mass": rng.uniform(100, 400, (3,)).astype(np.float32)},
        cand={"key": np.arange(1, 5, dtype=np.int64), "mass": np.array([150.1, 150.2, 150.3, 150.4], np.float32)},
    )


def test_from_z_outs_combines_saved_files_at_zero_cu(tmp_path: Path, monkeypatch) -> None:
    ju, z1, zb, uq, uc = _layout()
    st = _dummy_stores()
    dig = SC.bundle_digest("conf", 20, uq, uc, ju, st)
    paths = [_save_z(tmp_path / f"z_out_{i}.npz", z1 * f, zb, dig, "conf") for i, f in enumerate((1.0, 2.0))]
    z, b, info = SS.load_z_outs(paths, job_units=ju, n_real_jobs=20, bundle_digest=dig, population="conf")
    assert info["calibrated"] and info["spread_ratio"] == pytest.approx(2.0, rel=1e-5)
    np.testing.assert_allclose(z, 1.5 * z1, rtol=1e-5)
    assert np.all(b[np.isfinite(b)] == 0.0) and info["bundle_digest"] == dig
    seen = {}
    monkeypatch.setattr(SS, "prepare", lambda args: {"stores": st, "units_q": uq, "units_c": uc, "job_units": ju,
                                                     "n_real_jobs": 20})
    monkeypatch.setattr(SS, "finish", lambda prep, z_out, z_blind, args, extra: seen.update(z=z_out, extra=extra) or {})
    monkeypatch.setattr(SS.SC, "load_model", lambda *a, **k: pytest.fail("no checkpoint is loaded with --from-z-outs"))
    args = SS.build_argparser().parse_args(["--ckpt", "a.pt", "--out-dir", str(tmp_path), "--population", "conf",
                                            "--from-z-outs", *map(str, paths)])
    SS.run_local(args)
    np.testing.assert_allclose(seen["z"], 1.5 * z1, rtol=1e-5)
    assert seen["extra"]["z_source"] == "from_z_outs" and seen["extra"]["ensemble"]["calibrated"]
    args = SS.build_argparser().parse_args(["--ckpt", "a.pt", "--out-dir", str(tmp_path), "--population", "sel",
                                            "--from-z-outs", *map(str, paths)])
    with pytest.raises(ValueError):  # the digest binds the population too
        SS.run_local(args)


def test_saved_z_values_are_bound_to_their_bundle(tmp_path: Path) -> None:
    """Reviewer blocker 1: reversed job order, wrong shapes, wrong masks, foreign or missing digests are refused."""
    ju, z, zb, uq, uc = _layout()
    st = _dummy_stores()
    dig = SC.bundle_digest("sel", 20, uq, uc, ju, st)
    kw = dict(job_units=ju, n_real_jobs=20, bundle_digest=dig, population="sel")
    good = _save_z(tmp_path / "good.npz", z, zb, dig)
    SS.load_z_outs([good], **kw)
    rev_ju = ju[::-1].copy()  # the same z file scored on a bundle with the jobs in reverse order
    rev_dig = SC.bundle_digest("sel", 20, uq, uc, rev_ju, st)
    assert rev_dig != dig
    with pytest.raises(ValueError, match="bundle_digest"):
        SS.load_z_outs([good], job_units=rev_ju, n_real_jobs=20, bundle_digest=rev_dig, population="sel")
    with pytest.raises(ValueError, match="bundle_digest"):
        SS.load_z_outs([good, _save_z(tmp_path / "rev.npz", z[::-1], zb, rev_dig)], **kw)
    ju2 = np.array([[0, 1]], np.int64)  # a two-member job layout
    dig2 = SC.bundle_digest("sel", 1, uq, uc, ju2, st)
    bad_shape = _save_z(tmp_path / "shape.npz", np.zeros((2, 1), np.float32), np.zeros((1, 2), np.float32), dig2)
    with pytest.raises(ValueError, match="shape"):
        SS.load_z_outs([bad_shape], job_units=ju2, n_real_jobs=1, bundle_digest=dig2, population="sel")
    bad_blind = _save_z(tmp_path / "blind.npz", z, zb[:-1], dig)
    with pytest.raises(ValueError, match="z_blind shape"):
        SS.load_z_outs([bad_blind], **kw)
    z_hole = z.copy()
    z_hole[0, 0] = np.nan
    with pytest.raises(ValueError, match="valid job slots"):
        SS.load_z_outs([_save_z(tmp_path / "hole.npz", z_hole, zb, dig)], **kw)
    z_pad = np.nan_to_num(z)
    with pytest.raises(ValueError, match="valid job slots"):
        SS.load_z_outs([_save_z(tmp_path / "pad.npz", z_pad, zb, dig)], **kw)
    legacy = _save_z(tmp_path / "legacy.npz", z, zb, None)
    with pytest.raises(ValueError, match="allow-legacy-z-out"):
        SS.load_z_outs([legacy], **kw)
    _, _, info = SS.load_z_outs([legacy], allow_legacy=True, **kw)
    assert info["legacy_files"] == [str(legacy)]
    with pytest.raises(ValueError, match="population"):
        SS.load_z_outs([_save_z(tmp_path / "pop.npz", z, zb, dig, "conf")], **kw)


def _world_bundle(world, tmp_path: Path, population: str = "sel", recon_digest: str = "recon-v1") -> dict:
    inp = _stage_inputs()
    cache: dict = {}
    _run(world, inp, cache=cache)
    c = cache[PS.CACHE_KEY]
    short = inp["short"]
    ctx = PS.build_contexts(ref_side=c["reference_side"], cand_chem=c["cand_chem"],
                            smiles_short=np.array([inp["smiles"][i] for i in short], dtype=object), short=short,
                            mol=inp["mol"], keys_short=inp["keys"][short], formula_short=inp["col"]["formula_key"][short],
                            molecules=inp["molecules"], qspecs_of=c["query"], hides={}, n_proc=1)
    st, _ = ctx["B"].stores(ctx["qspecs"])
    uq, uc, ju = ctx["B"].unit_arrays()
    nr = len(ju)
    dig = SC.bundle_digest(population, nr, uq, uc, ju, st, recon_digest=recon_digest)
    bundle = SC.save_bundle(tmp_path / SS.out_name(population, "bundle.npz"), st, uq, uc, ju,
                            {"n_real_jobs": np.array([nr], np.int64), "population": np.array([population]),
                             "bundle_digest": np.array([dig]), "recon_digest": np.array([recon_digest])})
    return {"bundle": bundle, "st": st, "uq": uq, "uc": uc, "ju": ju, "nr": nr, "digest": dig, "recon": recon_digest}


def test_bundle_digest_binds_store_contents_and_reconstruction_mapping(world, tmp_path: Path) -> None:
    """Astra blocker #1 repro: swapping candidate-store rows or changing reconstruction identity/order with identical
    unit_q/unit_c/job_units MUST change bundle_digest and be refused by bundle_identity and load_z_outs."""
    from pipeline.orth_anacross.train import Stores

    wb = _world_bundle(world, tmp_path)
    st, uq, uc, ju, nr = wb["st"], wb["uq"], wb["uc"], wb["ju"], wb["nr"]
    assert len(st.cand["key"]) >= 3
    # Swap candidate-store rows 1 and 2 while keeping unit_q, unit_c, job_units completely unchanged
    perm = np.arange(len(st.cand["key"]))
    perm[1], perm[2] = perm[2], perm[1]
    swapped_cand = {k: np.asarray(v)[perm].copy() for k, v in st.cand.items()}
    st_swap = Stores(q=st.q, rspec=st.rspec, rel=st.rel, cand=swapped_cand)
    dig_swap = SC.bundle_digest("sel", nr, uq, uc, ju, st_swap, recon_digest=wb["recon"])
    assert dig_swap != wb["digest"], "swapping candidate-store rows with unchanged indices must change bundle_digest"
    # Verify actual model scores differ under the swap and load_z_outs refuses mixing or attaching them
    model = SC.load_model(world["ckpts"][0], torch.device("cpu"))
    z_orig = SC.score_bundle(model, st, uq, uc, ju, torch.device("cpu"), log=lambda *_: None)
    z_swap = SC.score_bundle(model, st_swap, uq, uc, ju, torch.device("cpu"), log=lambda *_: None)
    zb = np.where(ju[:nr] >= 0, 0.0, np.nan).astype(np.float32)
    assert not np.allclose(np.nan_to_num(z_orig), np.nan_to_num(z_swap))
    f_orig = _save_z(tmp_path / "z_orig.npz", z_orig, zb, wb["digest"], "sel")
    f_swap = _save_z(tmp_path / "z_swap.npz", z_swap, zb, dig_swap, "sel")
    with pytest.raises(ValueError, match="bundle_digest"):
        SS.load_z_outs([f_orig, f_swap], job_units=ju, n_real_jobs=nr, bundle_digest=wb["digest"], population="sel")
    with pytest.raises(ValueError, match="bundle_digest"):
        SS.load_z_outs([f_orig], job_units=ju, n_real_jobs=nr, bundle_digest=dig_swap, population="sel")
    # Also verify tampering with a store array on disk without updating digest is caught by bundle_identity
    tampered_bundle = SC.save_bundle(tmp_path / "tampered_store.npz", st_swap, uq, uc, ju,
                                     {"n_real_jobs": np.array([nr], np.int64), "population": np.array(["sel"]),
                                      "bundle_digest": np.array([wb["digest"]]),
                                      "recon_digest": np.array([wb["recon"]])})
    with pytest.raises(ValueError, match="does not match"):
        SC.bundle_identity(tampered_bundle)
    # Exercise real SS.reconstruction_digest(prep) on a production-shaped prep (list donor_ctx, dict stereo_ctx)
    from types import SimpleNamespace

    def _make_prep(row_keys: list[str], donor_list: list[int], ctx_nodes: list[int]) -> dict:
        U = SimpleNamespace(
            rows=pd.DataFrame({
                "dataset": ["enveda_natural_products"] * len(row_keys),
                "molecule_id": ["M1"] * len(row_keys),
                "key": row_keys,
                "orig_row": list(range(len(row_keys))),
            }),
            group_ptr=np.array([0, len(row_keys)], np.int64),
        )
        B = SimpleNamespace(
            refs=[(0, 0, 0, 0)],
            contexts=[{
                "kind": "real", "nodes": ctx_nodes, "cand_rows": [0, 1], "slates": [np.array([0, 1], np.int64)],
                "queries": [[0]], "g": 0,
            }],
        )
        return {
            "U": U, "B": B, "row_node": np.array(ctx_nodes, np.int64), "row_node_h": np.array(ctx_nodes, np.int64),
            "real_ctx": [0], "donor_ctx": donor_list, "twin_ctx": [], "stereo_ctx": {},
        }

    r0 = SS.reconstruction_digest(_make_prep(["K1", "K2"], [], [0, 1]))
    r_keys = SS.reconstruction_digest(_make_prep(["K2", "K1"], [], [0, 1]))
    r_donor = SS.reconstruction_digest(_make_prep(["K1", "K2"], [0], [0, 1]))
    r_nodes = SS.reconstruction_digest(_make_prep(["K1", "K2"], [], [1, 0]))
    assert r0 and len({r0, r_keys, r_donor, r_nodes}) == 4
    dig0 = SC.bundle_digest("sel", nr, uq, uc, ju, st, recon_digest=r0)
    f0 = _save_z(tmp_path / "z_recon0.npz", z_orig, zb, dig0, "sel")
    for r_mut in (r_keys, r_donor, r_nodes):
        dig_mut = SC.bundle_digest("sel", nr, uq, uc, ju, st, recon_digest=r_mut)
        assert dig0 != dig_mut
        with pytest.raises(ValueError, match="bundle_digest"):
            SS.load_z_outs([f0], job_units=ju, n_real_jobs=nr, bundle_digest=dig_mut, population="sel")


def test_bundle_identity_detects_tampering(world, tmp_path: Path) -> None:
    wb = _world_bundle(world, tmp_path)
    ident = SC.bundle_identity(wb["bundle"])
    assert ident["population"] == "sel" and ident["bundle_digest"] == wb["digest"]
    with open(wb["bundle"], "rb") as fh:
        z = np.load(fh, allow_pickle=False)
        arrs = {k: z[k] for k in z.files}
    tampered = dict(arrs, job_units=arrs["job_units"][::-1].copy())
    np.savez(tmp_path / "tampered.npz", **tampered)
    with pytest.raises(ValueError, match="does not match"):
        SC.bundle_identity(tmp_path / "tampered.npz")
    np.savez(tmp_path / "old.npz", **{k: v for k, v in arrs.items() if k not in ("x__bundle_digest", "x__population")})
    with pytest.raises(ValueError, match="without population"):
        SC.bundle_identity(tmp_path / "old.npz")


def test_eval_colab_multi_checkpoint_reuse_bundle_and_batch_units(world, tmp_path: Path, monkeypatch) -> None:
    from pipeline.orth_anacross import eval_colab_s_sel as E

    cmd = E.remote_command(3, 2400, 4, 16)
    assert "--ckpt /content/ckpt_0.pt /content/ckpt_1.pt /content/ckpt_2.pt" in cmd and "--batch-units 16" in cmd
    wb = _world_bundle(world, tmp_path)
    plans = {}

    def fake_job(**kw):
        plans.clear()
        plans.update(kw)
        return {"status": "dry_run"}

    import pipeline.colab_job as CJ

    monkeypatch.setattr(CJ, "run_colab_job", fake_job)
    monkeypatch.setattr(SS, "prepare", lambda args: pytest.fail("--reuse-bundle must skip CPU preparation"))
    base = ["--ckpt", "a.pt", "--extra-ckpt", "b.pt", "--out-dir", str(tmp_path), "--reuse-bundle", str(wb["bundle"]),
            "--dry-run"]
    assert E.main(base) == 0
    assert plans["dry_run"] is True and "--batch-units 2048" in plans["remote_cmd"]
    assert [r for _, r in plans["upload_files"]] == [E.REMOTE_BUNDLE, "/content/ckpt_0.pt", "/content/ckpt_1.pt"]
    assert [Path(local).name for _, local in plans["download_artifacts"]] == ["z_out_0.npz", "z_out_1.npz", "remote_meta.json"]
    assert E.main(base + ["--batch-units", "16"]) == 0
    assert "--batch-units 16" in plans["remote_cmd"], "reviewer blocker 4: the batch size must reach the remote"
    with pytest.raises(SystemExit, match="population"):
        E.main(base + ["--population", "conf"])


def test_remote_main_writes_one_z_file_per_checkpoint(world, tmp_path: Path) -> None:
    from pipeline.orth_anacross import eval_colab_s_sel as E

    wb = _world_bundle(world, tmp_path)
    assert E.remote_main(wb["bundle"], world["ckpts"][:2], tmp_path / "out", 256, 0) == 0
    meta = json.loads((tmp_path / "out" / "meta.json").read_text())
    assert [m["file"] for m in meta["checkpoints"]] == ["z_out_0.npz", "z_out_1.npz"]
    assert all(m["blind_max_abs"] == 0.0 for m in meta["checkpoints"]) and meta["bundle_digest"] == wb["digest"]
    files = [tmp_path / "out" / "z_out_0.npz", tmp_path / "out" / "z_out_1.npz"]
    z, b, info = SS.load_z_outs(files, job_units=wb["ju"], n_real_jobs=wb["nr"], bundle_digest=wb["digest"],
                                population="sel")
    assert info["n_checkpoints"] == 2 and np.all(b[np.isfinite(b)] == 0.0)


# ----------------------------------------------------------------------------- reviewer blockers 2 and 3


@pytest.mark.parametrize("mode", ["raw", "zscore"])
def test_abstaining_rows_stay_exact_under_the_variance_lock(mode) -> None:
    """Reviewer blocker 2 repro: sp_base=[-2,0,2], pot=[-1,1,0], row 2 abstains."""
    sb = np.array([-2.0, 0.0, 2.0])
    pot = np.array([-1.0, 1.0, 0.0])
    cov = np.array([True, True, False])
    new, st = PS.blend(sb, pot, np.zeros(3, np.int64), 1.0, mode, covered=cov)
    assert new[2] == 2.0
    assert f"{np.std(new) / np.std(sb):.6f}" == "1.000000" and abs(np.mean(new) - np.mean(sb)) < 1e-12
    assert abs(np.std(new[:2]) - np.std(sb[:2])) < 1e-12 and st["molecules_blended"] == 1
    assert st["max_abs_std_ratio_err"] < 1e-12
    new1, st1 = PS.blend(sb, pot, np.zeros(3, np.int64), 1.0, mode, covered=np.array([True, False, False]))
    assert np.array_equal(new1, sb) and st1["molecules_kept"] == 1  # fewer than 2 covered rows: unchanged


def test_all_relatives_hidden_scores_zero_and_keeps_scores(world, tmp_path: Path) -> None:
    """Reviewer blocker 3: every relative hidden -> an empty relative store; collation, scoring and the production
    scorer must not crash, and every score stays exact."""
    inp = _stage_inputs()
    ref = world["ref"]
    hide = tmp_path / "hide_all.parquet"
    obs = [o.decode() if isinstance(o, bytes) else str(o) for o in np.asarray(ref.spectrum_observation_key)]
    pd.DataFrame({"molecule_id": ["M1"] * len(obs), "observation_key": obs}).to_parquet(hide, index=False)
    cache: dict = {}
    out, info = _run(world, inp, hide=hide, cache=cache)
    assert np.array_equal(out, inp["score"]) and info["counts"]["jobs"] > 0
    assert info["stores"]["n_relative_entries"] == 0 and info["blend"]["rows_changed"] == 0
    c = cache[PS.CACHE_KEY]
    short = inp["short"]
    hides, _ = PS.read_hides(c, hide, ref, inp["molecules"])
    ctx = PS.build_contexts(ref_side=c["reference_side"], cand_chem=c["cand_chem"],
                            smiles_short=np.array([inp["smiles"][i] for i in short], dtype=object), short=short,
                            mol=inp["mol"], keys_short=inp["keys"][short], formula_short=inp["col"]["formula_key"][short],
                            molecules=inp["molecules"], qspecs_of=c["query"], hides=hides, n_proc=1)
    st, sinfo = ctx["B"].stores(ctx["qspecs"])
    assert sinfo["n_relative_entries"] == 0
    uq, uc, ju = ctx["B"].unit_arrays()
    model = SC.load_model(world["ckpts"][0], torch.device("cpu"))
    z = SC.score_bundle(model, st, uq, uc, ju, torch.device("cpu"), log=lambda *_: None)
    assert np.array_equal(np.isfinite(z), ju >= 0) and np.all(z[ju >= 0] == 0.0)
    pot, covered = PS.row_potentials(ctx, z, len(short))
    assert not covered.any() and np.all(pot == 0.0)


def test_manifest_refuses_external_check_and_outcome_paths(tmp_path: Path) -> None:
    """retrieval.Manifest's deny-list on top of the CASMI / sealed_1_3 lock: such paths are refused, never opened."""
    man = R.Manifest(allowed_roots=[tmp_path])
    for name in ("external_check", "final_slice_t1_outcome"):
        p = tmp_path / name / "x.parquet"
        with pytest.raises(PermissionError, match="refused locked path"):
            man.check(p)
    assert len(man.refused) == 2 and not (tmp_path / "external_check").exists()
