"""Unit & integration tests for Wave 20C Mass-VNP v2 (`v2_k1_r2r3_t30_k25` & `v2_cal_r1_r2r3_t30_k25`).

Covers:
  1. Zero-bloat hygiene (`config.py < 1000`, `stage.py` untouched, zero `pipeline.results`/`pickle` imports,
     all v2 weights `>= 0`, all 3 profiles validate in local & Kaggle modes).
  2. Bit-exact `0.0` backward parity for W19A `k1_r2r3_t30_k25` (even when pointed at a v2 asset directory).
  3. Full `v2_k1_r2r3_t30_k25` coverage: E2 (`parent_tier` 0/1), E1 (blind `Batch-NB` Top-3 across `mi_b != mi_a`
     with strict 0 self-edits), E3 (2-step cascades via `cascades_2step.json`), and strict `H_top1 == 0.0000`.
  4. Pure-RDKit (`MASS_SPEC_DISABLE_FAST_CHEM=1`), `_can_spawn()==False` single-process Kaggle path,
     `_featurize_ens4_only_safe` parity, and chunking (`chunk_size=1` vs `64`) `0.0` bit-exact invariance.
  5. `v2_cal_r1_r2r3_t30_k25`: Rank-1 trigger (`lib_max < 0.70`, `margin >= 7.0`), `lib_max` guard fallback to
     KEEP1 R2/R3, monotonic Rank-1 score interpolation, and `n_r1_swaps` / `inserted_r1` telemetry.
  6. Kaggle flat-file bundling (`kaggle_upload.mass_vnp_bundle_files`), `config.notebook_stack_options` optional
     `cascades_2step.json` copy (both present and absent), and 2-mol Kaggle commit-smoke read-only self-test.
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from clean.adducts import precursor_mz
from pipeline import config, fast_chem
from pipeline.deploy import kaggle_upload
from pipeline.formula import rules
from pipeline.formula_to_isomer import structures as ST
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank import combiner as rank_combiner
from pipeline.isomer_rank import mass_vnp as MV
from pipeline.isomer_rank.fusion import MOLECULE_SCHEMA, RANKED_SCHEMA

ROOT = Path(__file__).resolve().parents[2]


def _fk_of_smiles(smi: str) -> tuple[int, float]:
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    m = Chem.MolFromSmiles(smi)
    assert m is not None
    cnts = np.array(
        [
            sum(1 for a in m.GetAtoms() if a.GetSymbol() == el)
            + (sum(a.GetTotalNumHs() for a in m.GetAtoms()) if el == "H" else 0)
            for el in rules.ELEMENTS
        ],
        dtype=np.int64,
    )
    return int(rules.pack_keys(cnts[None, :])[0]), float(Descriptors.ExactMolWt(m))


def _make_stub_ranker(seed: int, dim: int = 16):
    rng = np.random.default_rng(seed)
    w = (np.abs(rng.normal(size=(4096, dim))) + 0.1).astype(np.float32)

    class _StubRanker:
        def __init__(self):
            self.device = "cpu"
            self._is_cuda = False

        def embed_dense(self, dense: np.ndarray, batch_size: int = 64) -> np.ndarray:
            out = dense.astype(np.float32) @ w
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            return out / np.maximum(norms, 1e-6)

        def embed_spectra(self, q_mzs, *_args) -> np.ndarray:
            n_s = len(q_mzs)
            v = np.ones((n_s, dim), dtype=np.float32)
            return v / np.linalg.norm(v, axis=1, keepdims=True)

    return _StubRanker()


def _build_synthetic_v2_fixture(tmp_path: Path, *, include_v2_assets: bool = True):
    """Build a self-contained synthetic 3-molecule batch exercising E2 (Tier-0 + Tier-1),
    E1 (blind Batch-NB Top-3 from lib-gated m2), and E3 (2-step cascade C-3H-6)."""
    vdir = tmp_path / ("vnp_v2" if include_v2_assets else "vnp_w19a")
    vdir.mkdir(parents=True, exist_ok=True)

    # Parents:
    #   Tier 0 (COCONUT+lib): Cc1ccc(O)cc1 (p-cresol, +CH2 -> COc1ccc(C)cc1)
    #   Tier 0 (COCONUT+lib): CCCCC(C)c1ccccc1 (2-step C-3H-6 -> CC(C)c1ccccc1 & CCCc1ccccc1)
    #   Tier 1 (Bioactive):   Oc1ccccc1 (phenol, +CH2 -> COc1ccccc1 anisole)
    par_specs = [
        ("Cc1ccc(O)cc1", True, True, 0),
        ("CCCCC(C)c1ccccc1", True, True, 0),
    ]
    if include_v2_assets:
        par_specs.append(("Oc1ccccc1", False, False, 1))

    p_rows = []
    lib_entries = []
    for smi, in_coco, in_lib, tier in par_specs:
        fk, mass = _fk_of_smiles(smi)
        ck = ST.competition_key(smi)
        row = {
            "exact_mass": mass,
            "formula_key": np.uint64(fk),
            "ik14": ck,
            "comp_key": ck,
            "smiles": smi,
            "in_coconut": in_coco,
            "in_lib": in_lib,
        }
        if include_v2_assets:
            row["parent_tier"] = np.uint8(tier)
        p_rows.append(row)
        if in_lib:
            lib_entries.append((ck, precursor_mz(mass, "[M+H]+")))

    p_df = pd.DataFrame(p_rows).sort_values("exact_mass").reset_index(drop=True)
    p_df.to_parquet(vdir / "clean_parents.parquet", index=False)

    n_lib = len(lib_entries)
    np.savez(
        vdir / "lib_consensus.npz",
        comp_keys=np.array([ck.encode("ascii") for ck, _ in lib_entries], dtype="|S14"),
        adduct_names=np.array([a.encode("ascii") for a in MV.CONSENSUS_ADDUCTS], dtype="|S16"),
        key_offsets=np.arange(n_lib + 1, dtype=np.int64),
        entry_key_idx=np.arange(n_lib, dtype=np.int32),
        entry_adduct_id=np.zeros(n_lib, dtype=np.uint8),
        entry_prec_mz=np.array([pmz for _, pmz in lib_entries], dtype=np.float64),
        entry_n_spec=np.ones(n_lib, dtype=np.int32),
        peak_offsets=np.arange(0, 5 * (n_lib + 1), 5, dtype=np.int64),
        peak_mz=np.array([50.0, 65.0, 77.0, 81.0, 91.0] * n_lib, dtype=np.float32),
        peak_it=np.full(5 * n_lib, 1.0 / math.sqrt(5.0), dtype=np.float32),
    )
    (vdir / "rxn_logodds.json").write_text(
        json.dumps({"logodds": {r.name: (4.0 if r.name == "o_methylation" else 0.5) for r in VNG.CURATED_REACTIONS}}),
        encoding="utf-8",
    )
    if include_v2_assets:
        (vdir / "cascades_2step.json").write_text(
            json.dumps({
                "schema_version": "w20c_2step_cascades/v1",
                "selected_cascades": [
                    {
                        "delta": [-3, -6, 0, 0, 0, 0, 0, 0, 0, 0],
                        "delta_str": "C-3H-6",
                        "logodds": 5.4,
                        "top_pairs": [
                            {"r1": "c_demethylation_aliph", "r2": "chain_shorten_c2", "logodds": 5.46},
                        ],
                    }
                ],
            }),
            encoding="utf-8",
        )

    # 3 molecules:
    #   m0: mass of COc1ccccc1 (anisole) -> rescued by Tier-1 phenol (E2) AND by batch neighbor m2 (E1)!
    #   m1: mass of CC(C)c1ccccc1 (cumene) -> rescued by Tier-0 2-step cascade C-3H-6 (E3)!
    #   m2: mass of Oc1ccccc1 (phenol), lib_max=0.95 (lib-gated!) with blind DB Top-1 = Oc1ccccc1
    q_smis = ["COc1ccccc1", "CC(C)c1ccccc1", "Oc1ccccc1"]
    molecules = ["m0", "m1", "m2"]
    fks_masses = [_fk_of_smiles(s) for s in q_smis]
    pmzs = [precursor_mz(m, "[M+H]+") for _, m in fks_masses]
    fks = [fk for fk, _ in fks_masses]

    spec = {
        "mol": np.arange(3, dtype=np.int64),
        "adduct": np.array(["[M+H]+"] * 3, dtype=object),
        "precursor_mz": np.array(pmzs, dtype=np.float64),
        "off": np.array([0, 5, 10, 15], dtype=np.int64),
        "mz": np.array([50.0, 65.0, 77.0, 81.0, 91.0] * 3, dtype=np.float64),
        "it": np.array([0.2, 0.2, 0.2, 0.2, 0.2] * 3, dtype=np.float64),
    }
    spec_pq = tmp_path / "spectra_v2.parquet"
    pd.DataFrame([
        {
            "molecule_id": mid,
            "adduct": "[M+H]+",
            "precursor_mz": pmz,
            "ms2_mzs": [50.0, 65.0, 77.0, 81.0, 91.0],
            "ms2_normalized_intensities": [0.2] * 5,
            "instrument_type": "timsTOF",
            "collision_energy_ev": [35.0],
        }
        for mid, pmz in zip(molecules, pmzs)
    ]).to_parquet(spec_pq, index=False)

    ranked_rows = []
    for mi, mid in enumerate(molecules):
        if mi == 2:
            # High-confidence lib-gated neighbor whose blind Top-1 is phenol (`Oc1ccccc1`)
            db_cands = [
                (ST.competition_key("Oc1ccccc1"), "Oc1ccccc1", 12.0),
                ("DB_M2_R2", "Cc1ccccn1", 4.0),
                ("DB_M2_R3", "CCc1ccccn1", 3.0),
            ]
        else:
            db_cands = [
                (f"DB_{mid}_R1", "CCc1ccccn1", 10.0),
                (f"DB_{mid}_R2", "CCCc1ccccn1", 5.0),
                (f"DB_{mid}_R3", "CCCCc1ccccn1", 4.0),
            ]
        for rk, (k, smi, sc) in enumerate(db_cands, start=1):
            ranked_rows.append({
                "molecule_id": mid,
                "rank": rk,
                "key": k,
                "smiles": smi,
                "formula_key": fks[mi],
                "formula_rank": 1,
                "score": sc,
                "prior": 0.0,
                "formula": 0.0,
                "spectral": sc,
                "fragment": 0.0,
                "analogue": 0.0,
                "library_cosine": (0.95 if (mi == 2 and rk == 1) else float("nan")),
                "library_spectra": (1 if (mi == 2 and rk == 1) else 0),
                "promoted": (mi == 2 and rk == 1),
                "source": "known" if mi == 2 else "index",
                "simulated": float("nan"),
            })
    ranked_in = pa.Table.from_pylist(ranked_rows, schema=RANKED_SCHEMA)
    mt_in = pa.Table.from_pylist(
        [
            {
                "molecule_id": mid,
                "isomer_status": "ok",
                "status": "ranked",
                "n_spectra": 1,
                "n_candidates": 3,
                "n_with_reference": (1 if mi == 2 else 0),
                "n_promoted": (1 if mi == 2 else 0),
                "n_guesses": 3,
            }
            for mi, mid in enumerate(molecules)
        ],
        schema=MOLECULE_SCHEMA,
    )
    mol_arr = np.repeat(np.arange(3, dtype=np.int64), 3)
    keys_arr = [r["key"] for r in ranked_rows]
    lib_arr = np.array([0.95 if (r["molecule_id"] == "m2" and r["rank"] == 1) else np.nan for r in ranked_rows])

    return {
        "vdir": vdir,
        "molecules": molecules,
        "spec": spec,
        "spec_pq": spec_pq,
        "ranked_in": ranked_in,
        "mt_in": mt_in,
        "mol_arr": mol_arr,
        "keys_arr": keys_arr,
        "lib_arr": lib_arr,
        "fks": fks,
        "pmzs": pmzs,
    }


def test_w20c_zero_bloat_and_config_hygiene():
    """Verify config.py < 1000 lines, stage.py untouched, clean AST imports, >=0 v2 weights, and all 3 profiles."""
    cfg_lines = (ROOT / "pipeline/config.py").read_text(encoding="utf-8").splitlines()
    assert len(cfg_lines) < 1000, f"pipeline/config.py line budget exceeded: {len(cfg_lines)}"

    diff_stage = subprocess.check_output(
        ["git", "--no-optional-locks", "diff", "main...HEAD", "--", "pipeline/isomer_rank/stage.py"],
        cwd=ROOT,
        text=True,
    )
    assert diff_stage.strip() == "", "pipeline/isomer_rank/stage.py must remain untouched!"

    # AST hygiene on pipeline/isomer_rank/mass_vnp.py: zero pipeline.results, legacy-pipeline, or pickle imports
    tree = ast.parse((ROOT / "pipeline/isomer_rank/mass_vnp.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                assert not al.name.startswith("pipeline.results")
                assert "legacy" not in al.name
                assert al.name != "pickle"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("pipeline.results")
            assert "legacy" not in node.module
            assert node.module != "pickle"

    # Mode registration & non-negative weights
    choices = set(config.SPEC_BY_KEY["mass_vnp_mode"].choices or ())
    assert "v2_k1_r2r3_t30_k25" in choices
    assert "v2_cal_r1_r2r3_t30_k25" in choices
    assert "v2_k1_r2r3_t30_k25" in MV.MASS_VNP_MODES
    assert "v2_cal_r1_r2r3_t30_k25" in MV.MASS_VNP_MODES
    assert len(MV.V2_STAGE1_WEIGHTS) == 13 and all(math.isfinite(w) and w >= 0.0 for w in MV.V2_STAGE1_WEIGHTS)
    assert len(MV.V2_STAGE2_WEIGHTS) == 15 and all(math.isfinite(w) and w >= 0.0 for w in MV.V2_STAGE2_WEIGHTS)

    # All 3 profiles validate cleanly in local & Kaggle modes and match exact parent base stacks
    p_0501 = config.PipelineConfig.from_profile("w19a_0501_mass_vnp")
    p_w18e = config.PipelineConfig.from_profile("w19a_w18e_mass_vnp")
    expected = [
        ("w20c_0501_mass_vnp_v2", p_0501, "v2_k1_r2r3_t30_k25"),
        ("w20c_w18e_mass_vnp_v2", p_w18e, "v2_k1_r2r3_t30_k25"),
        ("w20c_0501_mass_vnp_v2_calr1", p_0501, "v2_cal_r1_r2r3_t30_k25"),
    ]
    for pname, ref_cfg, exp_mode in expected:
        pcfg_local = config.PipelineConfig.from_profile(pname)
        pcfg_kag = config.PipelineConfig.from_profile(pname, kaggle_mode=True)
        assert pcfg_local.mass_vnp_mode == exp_mode
        assert pcfg_kag.mass_vnp_mode == exp_mode
        assert Path(str(pcfg_local.mass_vnp_dir)).name == "w20c_mass_vnp_v2"
        assert str(pcfg_kag.mass_vnp_dir) == "w20c_mass_vnp_v2"
        for spec in config.OPTION_SPECS:
            if spec.key in ("mass_vnp_dir", "mass_vnp_mode"):
                continue
            assert getattr(pcfg_local, spec.key) == getattr(ref_cfg, spec.key), f"{pname} mismatch on {spec.key}"


def test_w19a_bit_exact_backward_parity(tmp_path):
    """W19A mode `k1_r2r3_t30_k25` produces bit-exact 0.0 identical output on W19A vs v2 asset dirs."""
    # Add `"channel_corr"` and helper for exact table comparison (handling NaN==NaN cleanly)
    def _assert_tables_exact(t_a: pa.Table, t_b: pa.Table) -> None:
        pd.testing.assert_frame_equal(t_a.to_pandas(), t_b.to_pandas(), check_exact=True)

    # Also test W19A mode `k1_r2r3_t30_k25` with an active Tier-0 parent hit (`Cc1ccc(O)cc1` -> `COc1ccc(C)cc1`)
    fx_w19a = _build_synthetic_v2_fixture(tmp_path / "a", include_v2_assets=False)
    fx_v2 = _build_synthetic_v2_fixture(tmp_path / "b", include_v2_assets=True)
    # Give m0 the mass of COc1ccc(C)cc1 so Tier-0 parent p-cresol fires in BOTH W19A and v2 dirs,
    # while Tier-1 parent & 2-step cascade in fx_v2 MUST be completely ignored by W19A mode!
    fk_me, mass_me = _fk_of_smiles("COc1ccc(C)cc1")
    pmz_me = precursor_mz(mass_me, "[M+H]+")
    for fx in (fx_w19a, fx_v2):
        fx["spec"]["precursor_mz"][0] = pmz_me
        df_s = pd.read_parquet(fx["spec_pq"])
        df_s.loc[0, "precursor_mz"] = pmz_me
        df_s.to_parquet(fx["spec_pq"], index=False)

    cfg = SimpleNamespace(ranker={})
    stub_rks = [_make_stub_ranker(11), _make_stub_ranker(22)]
    cv2_cfg = {
        "channels": ["ranker"],
        "channel_scales": {"ranker": 0.05},
        "channel_corr": [[1.0]],
        "regime_weights": {
            "pos_mh": {"ranker": 1.0},
            "pos_other": {"ranker": 1.0},
            "neg_only": {"ranker": 1.0},
            "both": {"ranker": 1.0},
        },
        "regime_renorm": {"pos_mh": 1.0, "pos_other": 1.0, "neg_only": 1.0, "both": 1.0},
    }

    outs = []
    for fx in (fx_w19a, fx_v2):
        n_sl = len(fx["mol_arr"])
        r_out, mt_out, tel = MV.apply_mass_vnp_post_stage(
            ranked=fx["ranked_in"],
            mt=fx["mt_in"],
            molecules=fx["molecules"],
            mol=fx["mol_arr"],
            keys=fx["keys_arr"],
            col={},
            short=np.arange(n_sl, dtype=np.int64),
            library=fx["lib_arr"],
            spec=fx["spec"],
            spectra_path=fx["spec_pq"],
            cfg=cfg,
            opts={"mass_vnp_dir": str(fx["vdir"]), "mass_vnp_mode": "k1_r2r3_t30_k25"},
            mode_reference=object(),
            mode_hide=None,
            ranker=None,
            combiner_v2_cfg=cv2_cfg,
            cv2_new_sp_short=np.array([-5.0, -5.0, -5.0, -5.0, -5.0, -5.0, 10.0, 4.0, 3.0], dtype=np.float64),
            per_ckpt_cos={"__ordered__": [np.full(n_sl, -0.5, dtype=np.float64), np.full(n_sl, -0.5, dtype=np.float64)]},
            raw_ranker_cos_before_flare=np.full(n_sl, -0.5, dtype=np.float64),
            raw_glacier_before_iceberg=np.full(n_sl, np.nan, dtype=np.float64),
            raw_fiora_v2_short=np.full(n_sl, np.nan, dtype=np.float64),
            raw_fl_v1_short=np.full(n_sl, np.nan, dtype=np.float64),
            raw_fl_v2_short=np.full(n_sl, np.nan, dtype=np.float64),
            raw_ice_short=np.full(n_sl, np.nan, dtype=np.float64),
            eff_neg_null_energy="35ev",
            keep=25,
            threads=1,
            processes=1,
            model_cache={"ens4_rankers": stub_rks},
            log=lambda *_: None,
        )
        outs.append((r_out, mt_out, tel))

    r0, mt0, t0 = outs[0]
    r1, mt1, t1 = outs[1]
    assert t0["v2_enabled"] is False and t1["v2_enabled"] is False
    assert t0["stage1_candidates_total"] > 0
    assert t0["total_inserted"] >= 1
    assert t0["stage1_candidates_total"] == t1["stage1_candidates_total"]
    assert t0["stage2_candidates_scored"] == t1["stage2_candidates_scored"]
    assert t0["total_inserted"] == t1["total_inserted"]
    _assert_tables_exact(r0, r1)
    _assert_tables_exact(mt0, mt1)


def test_v2_e1_e2_e3_and_zero_self_edits(tmp_path):
    """Verify `v2_k1_r2r3_t30_k25` exercises E2 (Tier-1 Bioactive), E1 (blind Batch-NB Top-3 with 0 self-edits),
    and E3 (2-step cascades), inserts novel rescues at Rank 2+, and locks Rank 1 (`H_top1 == 0.0000`)."""
    fx = _build_synthetic_v2_fixture(tmp_path, include_v2_assets=True)
    assets = MV.load_mass_vnp_assets(fx["vdir"], log=lambda *_: None)
    assert assets["has_parent_tier"] is True
    assert assets["has_cascades_2step"] is True
    assert len(assets["cascades_2step"]) == 1

    # Direct E1 zero-self-edit check: even when a molecule's own entry sits in nb_index, mi_b == mi_a is skipped
    all_bmq, all_qcons = MV.build_query_blind_masses_and_consensus(fx["spec"], range(3))
    rrows_by_mol = {}
    for row in fx["ranked_in"].to_pandas().to_dict(orient="records"):
        mi = fx["molecules"].index(row["molecule_id"])
        rrows_by_mol.setdefault(mi, []).append(row)
    nb_idx = MV._build_blind_neighbor_index(3, all_bmq, rrows_by_mol, top_k_pred=3)

    # m0 (anisole) should get rescued via E1 from lib-gated neighbor m2 (phenol) with high shifted ModCos!
    e1_m0 = MV._enumerate_e1_batch_nb_one_mol(
        0, all_bmq[0], all_qcons[0], nb_idx, all_qcons, assets["rxn_logodds"], fx["molecules"], {}
    )
    assert "COc1ccccc1" in e1_m0, f"Expected anisole from blind Batch-NB m2 -> m0; got {list(e1_m0.keys())}"
    assert e1_m0["COc1ccccc1"]["n_par_e1"] >= 1
    assert e1_m0["COc1ccccc1"]["batch_ps_modcos"] > 0.9

    # Self-edit guard: if we put ONLY m2 in nb_index and query m2 against itself, output MUST be empty!
    nb_self_only = MV._build_blind_neighbor_index(3, {2: all_bmq[2]}, {2: rrows_by_mol[2]}, top_k_pred=3)
    e1_self = MV._enumerate_e1_batch_nb_one_mol(
        2, all_bmq[2], all_qcons[2], nb_self_only, all_qcons, assets["rxn_logodds"], fx["molecules"], {}
    )
    assert e1_self == {}, f"Self-edit leak detected: {e1_self}"

    # Hide-key guard: if m2's Top-1 phenol comp_key[:14] is hidden for m0, anisole MUST NOT come from m2!
    phenol_ik14 = ST.competition_key("Oc1ccccc1")[:14]
    e1_m0_hid = MV._enumerate_e1_batch_nb_one_mol(
        0, all_bmq[0], all_qcons[0], nb_idx, all_qcons, assets["rxn_logodds"], fx["molecules"], {},
        hidden_keys=frozenset({phenol_ik14}),
    )
    assert "COc1ccccc1" not in e1_m0_hid, f"Hidden neighbor key leaked into E1: {e1_m0_hid}"

    # Direct E2 Tier-1 check on m0 and E3 2-step check on m1
    e2_m0, _, _ = MV._enumerate_v2_e2_and_e3_screen_one_mol(0, all_bmq[0], all_qcons[0], True, frozenset(), assets)
    anisole_e2 = [r for r in e2_m0 if r["smiles"] == "COc1ccccc1"]
    assert anisole_e2 and anisole_e2[0]["n_par_t1"] == 1 and anisole_e2[0]["n_par_t0"] == 0

    _, e3_lib_m1, e3_coco_m1 = MV._enumerate_v2_e2_and_e3_screen_one_mol(
        1, all_bmq[1], all_qcons[1], True, frozenset(), assets
    )
    assert len(e3_lib_m1) >= 1 and len(e3_coco_m1) >= 1
    e3_m1 = MV._enumerate_e3_2step_for_mol(1, all_bmq[1], e3_lib_m1, assets)
    assert "CC(C)c1ccccc1" in e3_m1 and e3_m1["CC(C)c1ccccc1"]["n_par_e3"] >= 1

    # End-to-end `v2_k1_r2r3_t30_k25` with synthetic DB neural anchor so virtuals clear tau2=3.0!
    cfg = SimpleNamespace(ranker={})
    stub_rks = [_make_stub_ranker(101), _make_stub_ranker(202)]

    # Inject combiner_v2_cfg=None fallback where DB neural is lower than virtual (or patch place_mass_vnp_keep1?
    # Better: pass real aligned neural scores via small synthetic anchors!).
    cv2_cfg = {
        "channels": ["ranker"],
        "channel_scales": {"ranker": 0.05},
        "channel_corr": [[1.0]],
        "regime_weights": {
            "pos_mh": {"ranker": 1.0},
            "pos_other": {"ranker": 1.0},
            "neg_only": {"ranker": 1.0},
            "both": {"ranker": 1.0},
        },
        "regime_renorm": {"pos_mh": 1.0, "pos_other": 1.0, "neg_only": 1.0, "both": 1.0},
    }
    n_sl = len(fx["mol_arr"])
    r_out, mt_out, tel = MV.apply_mass_vnp_post_stage(
        ranked=fx["ranked_in"],
        mt=fx["mt_in"],
        molecules=fx["molecules"],
        mol=fx["mol_arr"],
        keys=fx["keys_arr"],
        col={},
        short=np.arange(n_sl, dtype=np.int64),
        library=fx["lib_arr"],
        spec=fx["spec"],
        spectra_path=fx["spec_pq"],
        cfg=cfg,
        opts={"mass_vnp_dir": str(fx["vdir"]), "mass_vnp_mode": "v2_k1_r2r3_t30_k25"},
        mode_reference=object(),
        mode_hide=None,
        ranker=None,
        combiner_v2_cfg=cv2_cfg,
        cv2_new_sp_short=np.array([-5.0, -5.0, -5.0, -5.0, -5.0, -5.0, 10.0, 4.0, 3.0], dtype=np.float64),
        per_ckpt_cos={"__ordered__": [np.full(n_sl, -0.5, dtype=np.float64), np.full(n_sl, -0.5, dtype=np.float64)]},
        raw_ranker_cos_before_flare=np.full(n_sl, -0.5, dtype=np.float64),
        raw_glacier_before_iceberg=np.full(n_sl, np.nan, dtype=np.float64),
        raw_fiora_v2_short=np.full(n_sl, np.nan, dtype=np.float64),
        raw_fl_v1_short=np.full(n_sl, np.nan, dtype=np.float64),
        raw_fl_v2_short=np.full(n_sl, np.nan, dtype=np.float64),
        raw_ice_short=np.full(n_sl, np.nan, dtype=np.float64),
        eff_neg_null_energy="35ev",
        keep=25,
        threads=1,
        processes=1,
        model_cache={"ens4_rankers": stub_rks},
        log=lambda *_: None,
    )
    assert tel["v2_enabled"] is True
    assert tel["allow_rank1"] is False
    assert tel["has_parent_tier"] is True
    assert tel["has_cascades_2step"] is True
    assert tel["e1_candidates_total"] > 0
    assert tel["e3_candidates_total"] > 0
    assert tel["molecules_lib_gated"] == 1
    assert tel["total_inserted"] >= 2
    assert tel["inserted_r1"] == 0 and tel["n_r1_swaps"] == 0
    assert tel["rank1_locked_verified"] is True
    assert tel["n_mol_errors"] == 0

    df_out = r_out.to_pandas()
    # Rank 1 unchanged on ALL 3 molecules (strict KEEP1 H_top1 == 0.0000!) and scores monotonic!
    for mid, exp_r1 in [("m0", "DB_m0_R1"), ("m1", "DB_m1_R1"), ("m2", ST.competition_key("Oc1ccccc1"))]:
        sub = df_out[df_out["molecule_id"] == mid].sort_values("rank")
        assert str(sub.iloc[0]["key"]) == exp_r1
        scores = sub["score"].to_numpy(dtype=np.float64)
        assert bool(np.all(np.diff(scores) <= 1e-12)), f"Non-monotonic scores for {mid}: {scores}"
    # m2 was lib-gated -> zero mass_vnp rows inserted
    assert int((df_out[(df_out["molecule_id"] == "m2") & (df_out["source"] == MV.MASS_VNP_SOURCE)]).shape[0]) == 0
    # m0 got anisole (E2 Tier-1 + E1 Batch-NB) and m1 got cumene (E3 2-step cascade) inserted!
    m0_vnp = set(df_out[(df_out["molecule_id"] == "m0") & (df_out["source"] == MV.MASS_VNP_SOURCE)]["smiles"])
    m1_vnp = set(df_out[(df_out["molecule_id"] == "m1") & (df_out["source"] == MV.MASS_VNP_SOURCE)]["smiles"])
    assert "COc1ccccc1" in m0_vnp
    assert "CC(C)c1ccccc1" in m1_vnp


def test_v2_pure_rdkit_chunk_parity_and_single_process(tmp_path, monkeypatch):
    """Verify `_featurize_ens4_only_safe` native/pure-RDKit parity AND bit-exact `0.0` chunk invariance
    (`stage1_chunk_size=1` vs `64`) with `fast_chem` OFF and `_can_spawn()==False` (exact Kaggle cell path!)."""
    smis = ["Oc1ccccc1", "COc1ccccc1", "CCCCC(C)c1ccccc1", "invalid_smiles_xyz"]
    if fast_chem.is_available():
        ref_l, ref_i, ref_c = fast_chem.batch_ens4_fingerprints(smis, n_threads=1)
        got_l, got_i, got_c = MV._featurize_ens4_only_rdkit_chunk(smis)
        np.testing.assert_array_equal(got_l, ref_l)
        np.testing.assert_array_equal(got_i, ref_i)
        np.testing.assert_array_equal(got_c, ref_c)

    monkeypatch.setattr(fast_chem, "is_available", lambda: False)
    monkeypatch.setattr(fast_chem, "has_tier1_native", lambda: False)
    monkeypatch.setattr(MV, "_can_spawn", lambda: False)

    fx = _build_synthetic_v2_fixture(tmp_path, include_v2_assets=True)
    cfg = SimpleNamespace(ranker={})
    stub_rks = [_make_stub_ranker(31), _make_stub_ranker(42)]
    cv2_cfg = {
        "channels": ["ranker"],
        "channel_scales": {"ranker": 0.05},
        "channel_corr": [[1.0]],
        "regime_weights": {
            "pos_mh": {"ranker": 1.0},
            "pos_other": {"ranker": 1.0},
            "neg_only": {"ranker": 1.0},
            "both": {"ranker": 1.0},
        },
        "regime_renorm": {"pos_mh": 1.0, "pos_other": 1.0, "neg_only": 1.0, "both": 1.0},
    }
    n_sl = len(fx["mol_arr"])
    res = []
    for cs in (1, 64):
        r_out, mt_out, tel = MV.apply_mass_vnp_post_stage(
            ranked=fx["ranked_in"],
            mt=fx["mt_in"],
            molecules=fx["molecules"],
            mol=fx["mol_arr"],
            keys=fx["keys_arr"],
            col={},
            short=np.arange(n_sl, dtype=np.int64),
            library=fx["lib_arr"],
            spec=fx["spec"],
            spectra_path=fx["spec_pq"],
            cfg=cfg,
            opts={"mass_vnp_dir": str(fx["vdir"]), "mass_vnp_mode": "v2_k1_r2r3_t30_k25"},
            mode_reference=object(),
            mode_hide=None,
            ranker=None,
            combiner_v2_cfg=cv2_cfg,
            cv2_new_sp_short=np.array([-5.0, -5.0, -5.0, -5.0, -5.0, -5.0, 10.0, 4.0, 3.0], dtype=np.float64),
            per_ckpt_cos={"__ordered__": [np.full(n_sl, -0.5, dtype=np.float64), np.full(n_sl, -0.5, dtype=np.float64)]},
            raw_ranker_cos_before_flare=np.full(n_sl, -0.5, dtype=np.float64),
            raw_glacier_before_iceberg=np.full(n_sl, np.nan, dtype=np.float64),
            raw_fiora_v2_short=np.full(n_sl, np.nan, dtype=np.float64),
            raw_fl_v1_short=np.full(n_sl, np.nan, dtype=np.float64),
            raw_fl_v2_short=np.full(n_sl, np.nan, dtype=np.float64),
            raw_ice_short=np.full(n_sl, np.nan, dtype=np.float64),
            eff_neg_null_energy="35ev",
            keep=25,
            threads=2,
            processes=2,
            model_cache={"ens4_rankers": stub_rks},
            stage1_chunk_size=cs,
            log=lambda *_: None,
        )
        res.append((r_out, mt_out, tel))

    assert res[0][2]["fast_chem_tier1_native"] is False
    assert res[0][2]["fast_chem_available"] is False
    assert res[0][2]["stage1_chunks"] == 2 and res[1][2]["stage1_chunks"] == 1
    assert res[0][2]["total_inserted"] >= 2
    pd.testing.assert_frame_equal(res[0][0].to_pandas(), res[1][0].to_pandas(), check_exact=True)
    pd.testing.assert_frame_equal(res[0][1].to_pandas(), res[1][1].to_pandas(), check_exact=True)


def test_v2_cal_r1_trigger_lib_guard_and_monotonic_scores(tmp_path):
    """Verify `v2_cal_r1_r2r3_t30_k25` matches `cal_r1_oof_report.json` unanimous majority `(tau1=9.0, r1_lib_gate=0.60)`,
    triggers Rank-1 swap only under `(lib_max < 0.60, margin >= 9.0)`, falls back to KEEP1 R2/R3, preserves monotonic
    Rank-1 display scores, and records accurate telemetry."""
    cal_rep = json.loads((ROOT / "pipeline/results/w20c_mass_vnp_v2/cal_r1_oof_report.json").read_text(encoding="utf-8"))
    rec_p = cal_rep["recommended_production_frozen_params"]
    mcfg = MV.MASS_VNP_MODES["v2_cal_r1_r2r3_t30_k25"]
    assert float(mcfg["tau1"]) == float(rec_p["tau1"]) == 9.0
    assert float(mcfg["r1_lib_gate"]) == float(rec_p["r1_lib_gate"]) == 0.60
    assert float(mcfg["ps1_min"]) == float(rec_p["ps1_min"]) == 0.0

    db_keys = ["DB1", "DB2", "DB3", "DB4"]
    db_neural = [10.0, 8.0, 7.0, 6.0]
    vcands = [
        {"comp_key": "V1", "score_p2": 5.0, "s_neural_virt": 19.5, "ps_modcos": 0.4, "batch_ps_modcos": 0.0},
        {"comp_key": "V2", "score_p2": 4.0, "s_neural_virt": 12.0, "ps_modcos": 0.2, "batch_ps_modcos": 0.0},
    ]

    # Case 1: lib_max=0.50 < 0.60 and margin=9.5 >= 9.0 -> fires Rank 1 swap!
    slots, info = MV.place_mass_vnp_cal_r1(db_keys, db_neural, vcands, lib_max=0.50, r1_lib_gate=0.60, tau1=9.0)
    assert info["n_r1"] == 1
    assert slots[0][0] == "vnp" and slots[0][1]["comp_key"] == "V1"
    assert slots[1] == ("db", 0)

    # Case 2: 0.60 <= lib_max=0.65 < 0.80 -> Rank-1 blocked, clean fallback to KEEP1 R2/R3!
    slots2, info2 = MV.place_mass_vnp_cal_r1(db_keys, db_neural, vcands, lib_max=0.65, r1_lib_gate=0.60, tau1=9.0)
    assert info2["n_r1"] == 0 and info2["n_r2"] >= 1
    assert slots2[0] == ("db", 0)
    assert slots2[1][0] == "vnp" and slots2[1][1]["comp_key"] == "V1"

    # Case 3: lib_max=0.50 but margin=8.5 < 9.0 -> Rank-1 blocked, clean fallback to KEEP1 R2!
    vc_low = [{"comp_key": "V1", "score_p2": 5.0, "s_neural_virt": 18.5, "ps_modcos": 0.8, "batch_ps_modcos": 0.0}]
    slots3, info3 = MV.place_mass_vnp_cal_r1(db_keys, db_neural, vc_low, lib_max=0.50, r1_lib_gate=0.60, tau1=9.0)
    assert info3["n_r1"] == 0 and info3["n_r2"] == 1 and slots3[0] == ("db", 0)

    # Case 4: lib_max=0.85 >= 0.80 -> fully lib-gated!
    slots4, info4 = MV.place_mass_vnp_cal_r1(db_keys, db_neural, vcands, lib_max=0.85, r1_lib_gate=0.60, tau1=9.0)
    assert info4["lib_gated"] is True and info4["n_inserted"] == 0

    # Monotonic score interpolation when Rank 1 is a mass_vnp row whose raw s_neural_virt < DB composite score
    emitted = [
        {"rank": 1, "source": MV.MASS_VNP_SOURCE, "score": 8.0, "spectral": 8.0},
        {"rank": 2, "source": "index", "score": 15.0, "spectral": 1.0},
        {"rank": 3, "source": "index", "score": 12.0, "spectral": 0.5},
    ]
    MV.assign_monotonic_inserted_scores(emitted)
    assert emitted[0]["score"] > emitted[1]["score"] > emitted[2]["score"]
    assert emitted[0]["spectral"] == 8.0  # raw neural score preserved!

    # End-to-end `v2_cal_r1_r2r3_t30_k25` run verifying Rank-1 swap & telemetry
    fx = _build_synthetic_v2_fixture(tmp_path, include_v2_assets=True)
    cfg = SimpleNamespace(ranker={})
    stub_rks = [_make_stub_ranker(101), _make_stub_ranker(202)]
    cv2_cfg = {
        "channels": ["ranker"],
        "channel_scales": {"ranker": 0.05},
        "channel_corr": [[1.0]],
        "regime_weights": {
            "pos_mh": {"ranker": 1.0},
            "pos_other": {"ranker": 1.0},
            "neg_only": {"ranker": 1.0},
            "both": {"ranker": 1.0},
        },
        "regime_renorm": {"pos_mh": 1.0, "pos_other": 1.0, "neg_only": 1.0, "both": 1.0},
    }
    n_sl = len(fx["mol_arr"])
    r_out, _, tel = MV.apply_mass_vnp_post_stage(
        ranked=fx["ranked_in"],
        mt=fx["mt_in"],
        molecules=fx["molecules"],
        mol=fx["mol_arr"],
        keys=fx["keys_arr"],
        col={},
        short=np.arange(n_sl, dtype=np.int64),
        library=fx["lib_arr"],
        spec=fx["spec"],
        spectra_path=fx["spec_pq"],
        cfg=cfg,
        opts={"mass_vnp_dir": str(fx["vdir"]), "mass_vnp_mode": "v2_cal_r1_r2r3_t30_k25"},
        mode_reference=object(),
        mode_hide=None,
        ranker=None,
        combiner_v2_cfg=cv2_cfg,
        cv2_new_sp_short=np.array([-8.0, -8.0, -8.0, -8.0, -8.0, -8.0, 10.0, 4.0, 3.0], dtype=np.float64),
        per_ckpt_cos={"__ordered__": [np.full(n_sl, -0.6, dtype=np.float64), np.full(n_sl, -0.6, dtype=np.float64)]},
        raw_ranker_cos_before_flare=np.full(n_sl, -0.6, dtype=np.float64),
        raw_glacier_before_iceberg=np.full(n_sl, np.nan, dtype=np.float64),
        raw_fiora_v2_short=np.full(n_sl, np.nan, dtype=np.float64),
        raw_fl_v1_short=np.full(n_sl, np.nan, dtype=np.float64),
        raw_fl_v2_short=np.full(n_sl, np.nan, dtype=np.float64),
        raw_ice_short=np.full(n_sl, np.nan, dtype=np.float64),
        eff_neg_null_energy="35ev",
        keep=25,
        threads=1,
        processes=1,
        model_cache={"ens4_rankers": stub_rks},
        log=lambda *_: None,
    )
    assert tel["allow_rank1"] is True
    assert tel["inserted_r1"] >= 1
    assert tel["n_r1_swaps"] == tel["inserted_r1"]
    assert tel["rank1_changed_frac"] > 0.0
    assert tel["n_mol_errors"] == 0
    df_out = r_out.to_pandas()
    for mid in fx["molecules"]:
        sub = df_out[df_out["molecule_id"] == mid].sort_values("rank")
        scores = sub["score"].to_numpy(dtype=np.float64)
        assert bool(np.all(np.diff(scores) <= 1e-12)), f"Non-monotonic cal_r1 scores for {mid}: {scores}"


def test_v2_kaggle_bundle_notebook_copy_and_commit_selftest(tmp_path, monkeypatch):
    """Verify `kaggle_upload.mass_vnp_bundle_files`, `config.notebook_stack_options` flat-file fallback
    with/without `cascades_2step.json`, and 2-mol Kaggle commit-smoke self-test for both v2 modes."""
    # 1. Bundle specs without vs with cascades_2step.json
    d_w19a = tmp_path / "bundle_w19a"
    d_w19a.mkdir()
    for fn in ("clean_parents.parquet", "lib_consensus.npz", "rxn_logodds.json"):
        (d_w19a / fn).write_bytes(b"ok")
    b_w19a = kaggle_upload.mass_vnp_bundle_files(SimpleNamespace(mass_vnp_dir=str(d_w19a)))
    assert len(b_w19a) == 3
    assert [s.split(":")[-1] for s in b_w19a] == ["clean_parents.parquet", "lib_consensus.npz", "rxn_logodds.json"]

    d_v2 = tmp_path / "bundle_v2"
    d_v2.mkdir()
    for fn in ("clean_parents.parquet", "lib_consensus.npz", "rxn_logodds.json", "cascades_2step.json"):
        (d_v2 / fn).write_bytes(b"ok")
    b_v2 = kaggle_upload.mass_vnp_bundle_files(SimpleNamespace(mass_vnp_dir=str(d_v2)))
    assert len(b_v2) == 4
    assert [s.split(":")[-1] for s in b_v2] == [
        "clean_parents.parquet", "lib_consensus.npz", "rxn_logodds.json", "cascades_2step.json",
    ]

    # 2. config.notebook_stack_options flat-file Kaggle fallback (both W19A 3-file and W20C 4-file!)
    for label, src_dir, exp_files in [
        ("w19a_flat", d_w19a, {"clean_parents.parquet", "lib_consensus.npz", "rxn_logodds.json"}),
        ("v2_flat", d_v2, {"clean_parents.parquet", "lib_consensus.npz", "rxn_logodds.json", "cascades_2step.json"}),
    ]:
        copy_root = tmp_path / f"local_{label}"
        copy_root.mkdir()

        def _one_fn(name: str, _s=src_dir) -> Path:
            p = _s / str(name)
            if p.is_file():
                return p
            raise SystemExit(f"missing {name}")

        def _copy_fn(src: Path, tag: str, _r=copy_root) -> Path:
            out_dir = _r / tag
            out_dir.mkdir(parents=True, exist_ok=True)
            dst = out_dir / Path(src).name
            dst.write_bytes(Path(src).read_bytes())
            return dst

        opts = config.notebook_stack_options(
            {"MASS_VNP_DIR": "w20c_mass_vnp_v2", "MASS_VNP_MODE": "v2_k1_r2r3_t30_k25"},
            one_fn=_one_fn,
            copy_fn=_copy_fn,
        )
        got_dir = Path(opts["mass_vnp_dir"])
        assert {p.name for p in got_dir.iterdir()} == exp_files

    # 3. Kaggle 2-mol commit-smoke read-only self-test (pure-RDKit + _can_spawn()==False) for BOTH v2 modes!
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    monkeypatch.setattr(fast_chem, "is_available", lambda: False)
    monkeypatch.setattr(fast_chem, "has_tier1_native", lambda: False)
    monkeypatch.setattr(MV, "_can_spawn", lambda: False)

    fx = _build_synthetic_v2_fixture(tmp_path / "st", include_v2_assets=True)
    cfg = SimpleNamespace(ranker={})
    stub_rks = [_make_stub_ranker(7), _make_stub_ranker(8)]
    all_lib_high = np.full(len(fx["mol_arr"]), 0.96, dtype=np.float64)
    cv2_cfg = {
        "channels": ["ranker"],
        "channel_scales": {"ranker": 0.05},
        "channel_corr": [[1.0]],
        "regime_weights": {
            "pos_mh": {"ranker": 1.0},
            "pos_other": {"ranker": 1.0},
            "neg_only": {"ranker": 1.0},
            "both": {"ranker": 1.0},
        },
        "regime_renorm": {"pos_mh": 1.0, "pos_other": 1.0, "neg_only": 1.0, "both": 1.0},
    }
    n_sl = len(fx["mol_arr"])
    for mode in ("v2_k1_r2r3_t30_k25", "v2_cal_r1_r2r3_t30_k25"):
        r_out, mt_out, tel = MV.apply_mass_vnp_post_stage(
            ranked=fx["ranked_in"],
            mt=fx["mt_in"],
            molecules=fx["molecules"],
            mol=fx["mol_arr"],
            keys=fx["keys_arr"],
            col={},
            short=np.arange(n_sl, dtype=np.int64),
            library=all_lib_high,
            spec=fx["spec"],
            spectra_path=fx["spec_pq"],
            cfg=cfg,
            opts={"mass_vnp_dir": str(fx["vdir"]), "mass_vnp_mode": mode},
            mode_reference=object(),
            mode_hide=None,
            ranker=None,
            combiner_v2_cfg=cv2_cfg,
            cv2_new_sp_short=np.full(n_sl, -8.0, dtype=np.float64),
            per_ckpt_cos={"__ordered__": [np.full(n_sl, -0.6, dtype=np.float64), np.full(n_sl, -0.6, dtype=np.float64)]},
            raw_ranker_cos_before_flare=np.full(n_sl, -0.6, dtype=np.float64),
            raw_glacier_before_iceberg=np.full(n_sl, np.nan, dtype=np.float64),
            raw_fiora_v2_short=np.full(n_sl, np.nan, dtype=np.float64),
            raw_fl_v1_short=np.full(n_sl, np.nan, dtype=np.float64),
            raw_fl_v2_short=np.full(n_sl, np.nan, dtype=np.float64),
            raw_ice_short=np.full(n_sl, np.nan, dtype=np.float64),
            eff_neg_null_energy="35ev",
            keep=25,
            threads=1,
            processes=1,
            model_cache={"ens4_rankers": stub_rks},
            log=lambda *_: None,
        )
        assert tel["total_inserted"] == 0
        assert tel["molecules_lib_gated"] == 3
        st = tel.get("commit_selftest")
        assert st is not None and st["triggered"] is True
        assert st["n_mol_errors"] == 0
        assert st["fast_chem_tier1_native"] is False
        assert st["stage1_candidates_total"] > 0
        assert st["output_discarded_unchanged"] is True
        pd.testing.assert_frame_equal(r_out.to_pandas(), fx["ranked_in"].to_pandas(), check_exact=True)
        pd.testing.assert_frame_equal(mt_out.to_pandas(), fx["mt_in"].to_pandas(), check_exact=True)
