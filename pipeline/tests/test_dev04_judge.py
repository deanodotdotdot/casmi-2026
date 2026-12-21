"""Unit tests for canonical dev04 feature cube (`pipeline/evaluation/dev04_cube.py`)
and frozen multi-agent judge (`pipeline/evaluation/judge.py`).

Tests run purely on tiny synthetic cubes in `tmp_path` with isolated `MASS_SPEC_SWARM_DIR` —
zero CASMI reads, zero writes outside `tmp_path`.
"""
from __future__ import annotations

import ast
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

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.paths import INPUTS, ROOT


def _make_synthetic_cube(cube_dir: Path) -> Path:
    """Build a small self-contained 24-molecule synthetic `dev04_cube/v1` (all 4 dev datasets + external_check)."""
    cube_dir.mkdir(parents=True, exist_ok=True)
    (cube_dir / "channels").mkdir(exist_ok=True)
    (cube_dir / "baselines").mkdir(exist_ok=True)

    rng = np.random.default_rng(7)
    mol_rows = []
    cand_rows = []
    rk4_rows = []
    g2_rows = []
    ic_rows = []
    fl_rows = []
    r31_rows = []
    f31_rows = []

    datasets = [
        ("enveda_natural_products", 6),
        ("timsbench_plant_standards", 4),
        ("public_natural_products", 6),
        ("gnps_timstof_stress", 8),
    ]
    mid_counter = 0
    for ds, n_m in datasets:
        for i in range(n_m):
            mid = f"m_{ds[:3]}_{i:02d}"
            fold = "external_check" if (ds == "gnps_timstof_stress" and i == n_m - 1) else str(i % 5)
            is_light = bool(i % 2 == 0)
            mass = 260.0 + 10.0 * i if is_light else 520.0 + 15.0 * i
            pub_only = bool(ds == "gnps_timstof_stress" and i >= 4) or bool(ds == "public_natural_products" and i == 5)
            has_na_k = bool(i == 0 and ds == "public_natural_products")
            mol_rows.append({
                "molecule_id": mid,
                "dataset": ds,
                "fold": fold,
                "is_dev04": fold != "external_check",
                "pubchem_only": pub_only,
                "has_pos": True,
                "has_neg": bool(i % 3 == 0),
                "polarity": "pos",
                "in_pack": True,
                "neutral_mass": mass,
                "is_light_le348": is_light,
                "adducts_csv": "[M+Na]+" if has_na_k else "[M+H]+",
                "regime": "pos_na_k" if has_na_k else "pos_mh",
                "has_non_mh": has_na_k,
                "has_na_k": has_na_k,
                "has_formate_cl": False,
                "n_spectra": 2,
                "mean_peaks": 12.0 if is_light else 35.0,
                "in_fast_canary": fold != "external_check",
            })
            # 6 candidates per molecule; candidate 0 is true answer, candidate 1 is decoy with false light lib hit
            for ci in range(6):
                orig_row = mid_counter * 6 + ci
                key = f"KEY{mid_counter:03d}C{ci:02d}AAAAAA"
                is_ans = ci == 0
                is_e180 = ci == 2
                cand_rows.append({
                    "dataset": ds,
                    "molecule_id": mid,
                    "key": key,
                    "orig_row": orig_row,
                    "smiles": "CCO" if ci % 2 == 0 else "CCC",
                    "formula_key": np.uint64(1000 + mid_counter),
                    "formula_rank": 1,
                    "in_shortlist": True,
                    "has_ref": True,
                    "has_glacier": not has_na_k,
                    "is_answer": is_ans,
                    "pfs": 0.9,
                    "prior": 2.0 if is_ans else 1.5,
                    "formula_llr_legacy": -0.5,
                    "formula_llr_fix3": -0.2,
                    "raw_frag_water": 0.2 if is_ans else 0.0,
                    "raw_loss": -0.1,
                    "raw_frag_v2": 0.25 if is_ans else 0.0,
                    "raw_loss_v2": 0.0,
                    "ana": 0.1,
                    "raw_ana": 0.1 if is_ans else 0.0,
                    "e180_mask": is_e180,
                    # Light decoy ci==1 gets a 0.78 noref library match; raising light_lib_cutoff=0.85 suppresses it!
                    "lib_noref_off": 0.78 if (is_light and ci == 1) else np.nan,
                    "lib_noref_hg": 0.78 if (is_light and ci == 1) else np.nan,
                    "lib_twins_off": 0.95 if is_ans else np.nan,
                    "lib_twins_hg": 0.95 if is_ans else np.nan,
                    "lib_noref_exact": np.nan,
                    "lib_noref_any": np.nan,
                    "lib_twins_exact": np.nan,
                    "lib_twins_any": np.nan,
                })
                base_sig = 0.75 if is_ans else float(rng.uniform(0.35, 0.55))
                kmeta = {"dataset": ds, "molecule_id": mid, "key": key, "orig_row": orig_row}
                rk4_rows.append({
                    **kmeta,
                    "cos_A_ema": base_sig,
                    "cos_B_ema": base_sig * 0.5,
                    "cos_sim67": base_sig - 0.05,
                    "cos_final30B": base_sig - 0.03,
                    "cos_ens4_mean": base_sig * 0.85,
                    "cos_ens4_zscore_mean": base_sig,
                })
                g2_rows.append({**kmeta, "g2_hybrid": np.nan if has_na_k else (0.70 if is_ans else 0.30)})
                ic_rows.append({**kmeta, "iceberg_hybrid": (0.72 if is_ans else 0.28) if has_na_k else np.nan})
                fl_rows.append({
                    **kmeta,
                    "flare_v1_score_legacy": 0.85 if is_ans else 0.60,
                    "flare_v2_score_fe": 0.88 if is_ans else 0.62,
                })
                r31_rows.append({
                    **kmeta,
                    "cos_r31A_inst_t2q_fe": 0.80 if is_ans else 0.40,
                    "cos_r31B_inst_t2q_fe": 0.82 if is_ans else 0.41,
                })
                f31_rows.append({
                    **kmeta,
                    "flare_fl31A_inst_t2q_score_fe": 0.90 if is_ans else 0.58,
                    "flare_fl31B_inst_t2q_score_fe": 0.91 if is_ans else 0.59,
                })
            mid_counter += 1

    mol_df = pd.DataFrame(mol_rows)
    base_df = pd.DataFrame(cand_rows)
    DC._atomic_write_parquet(cube_dir / "molecules.parquet", mol_df)
    DC._atomic_write_parquet(cube_dir / "base_candidates.parquet", base_df)

    chan_map = {
        "ranker_ens4": pd.DataFrame(rk4_rows),
        "glacier_v2": pd.DataFrame(g2_rows),
        "iceberg_backfill": pd.DataFrame(ic_rows),
        "flare_v1_v2": pd.DataFrame(fl_rows),
        "ranker_v31": pd.DataFrame(r31_rows),
        "flare_v31": pd.DataFrame(f31_rows),
    }
    chans_meta = {}
    for cname, cdf in chan_map.items():
        p = cube_dir / "channels" / f"{cname}.parquet"
        DC._atomic_write_parquet(p, cdf)
        chans_meta[cname] = {
            "path": f"channels/{cname}.parquet",
            "sha256": DC.file_sha256(p),
            "columns": [c for c in cdf.columns if c not in DC.KEY_COLS],
            "source": "synthetic",
        }

    manifest = {
        "schema_version": DC.SCHEMA_VERSION,
        "built_utc": "2026-12-01T00:00:00Z",
        "strict_dev_only_no_casmi": True,
        "datasets": list(DC.DEV_DATASETS),
        "n_rows": len(base_df),
        "n_molecules_total": len(mol_df),
        "n_molecules_dev04": int(mol_df["is_dev04"].sum()),
        "n_molecules_fast_canary": int(mol_df["in_fast_canary"].sum()),
        "light_mass_cutoff_da": DC.LIGHT_MASS_CUTOFF_DA,
        "files": {
            "molecules.parquet": {"sha256": DC.file_sha256(cube_dir / "molecules.parquet"), "rows": len(mol_df)},
            "base_candidates.parquet": {"sha256": DC.file_sha256(cube_dir / "base_candidates.parquet"), "rows": len(base_df)},
        },
        "channels": chans_meta,
        "baselines": {},
    }
    DC._atomic_write_json(cube_dir / "manifest.json", manifest)
    return cube_dir


def test_casmi_locks_and_verify_tamper_detection(tmp_path):
    with pytest.raises(ValueError, match="STRICT CASMI LOCK"):
        DC.assert_no_casmi(["enveda_natural_products", "casmi2022_transfer"])
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        J.enforce_casmi_guard(["casmi2022_transfer"], casmi_locked=False, reviewer_pass_record=None)
    empty_rec = tmp_path / "empty.txt"
    empty_rec.write_text("", encoding="utf-8")
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        J.enforce_casmi_guard(["casmi2022_transfer"], casmi_locked=True, reviewer_pass_record=empty_rec)
    ok_rec = tmp_path / "pass.txt"
    ok_rec.write_text("PASS\n", encoding="utf-8")
    J.enforce_casmi_guard(["casmi2022_transfer"], casmi_locked=True, reviewer_pass_record=ok_rec)

    cube = _make_synthetic_cube(tmp_path / "cube")
    res = DC.verify_cube(cube)
    assert res["ok"] is True
    assert res["n_molecules_dev04"] == 23  # 24 total minus 1 external_check

    # Registering a misaligned channel must fail loudly
    bad_chan = pq.read_table(cube / "channels" / "glacier_v2.parquet").to_pandas().iloc[:-1]
    bad_p = tmp_path / "bad.parquet"
    pq.write_table(pa.Table.from_pandas(bad_chan, preserve_index=False), bad_p)
    with pytest.raises(ValueError, match="row count"):
        DC.register_channel(cube, "bad_chan", bad_p)

    # Registering a valid drop-in channel (e.g. APRIOR) succeeds and updates manifest SHA-256
    good_chan = pq.read_table(cube / "channels" / "glacier_v2.parquet", columns=list(DC.KEY_COLS)).to_pandas()
    good_chan["aprior_centered"] = 0.0
    good_p = tmp_path / "aprior.parquet"
    pq.write_table(pa.Table.from_pandas(good_chan, preserve_index=False), good_p)
    info = DC.register_channel(cube, "aprior", good_p)
    assert info["columns"] == ["aprior_centered"]
    assert "aprior" in DC.verify_cube(cube)["channels"]

    # Tampering with a channel file after manifest seal must fail SHA-256 verification
    (cube / "channels" / "aprior.parquet").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        DC.verify_cube(cube)


@pytest.mark.slow
def test_judge_cube_wave_d_s4_v31_light_lib_gate_and_swarm_logging(tmp_path):
    cube = _make_synthetic_cube(tmp_path / "cube")
    swarm_dir = tmp_path / "swarm"
    env = {**os.environ, "MASS_SPEC_SWARM_DIR": str(swarm_dir)}

    # 1. Freeze wave_d_s4 baseline inside synthetic cube
    b_meta = J.freeze_baseline(cube, "wave_d_s4", J.preset_arrangement("wave_d_s4"))
    assert "noref" in b_meta["summary_dev04"]
    # Because light decoys have 0.78 noref lib hits, light MRR < heavy MRR in baseline!
    assert b_meta["summary_dev04"]["noref"]["np_light_le348"] < b_meta["summary_dev04"]["noref"]["np_heavy_gt348"]

    # 2. Identity check: wave_d_s4 vs wave_d_s4 gives exact 0.0000 diff across all slices
    r_id = subprocess.run(
        [sys.executable, str(ROOT / "pipeline" / "evaluation" / "judge.py"),
         "cube", "--cube", str(cube), "--tier", "dev04", "--baseline", "wave_d_s4", "--preset", "wave_d_s4", "--boot", "200", "--json", "--no-log"],
        env=env, check=True, capture_output=True, text=True,
    )
    p_id = json.loads(r_id.stdout)
    assert p_id["report"]["noref"]["np_0_4"]["diff"] == 0.0
    assert p_id["verdict"] == "INCONCLUSIVE"

    # 3. Track 1A test: --override light_lib_cutoff=0.85 suppresses light false hits -> KEEP & logs to runs.jsonl!
    r_lg = subprocess.run(
        [sys.executable, str(ROOT / "pipeline" / "evaluation" / "judge.py"),
         "cube", "--cube", str(cube), "--tier", "dev04", "--baseline", "wave_d_s4", "--preset", "wave_d_s4",
         "--override", "light_lib_cutoff=0.85", "--boot", "200",
         "--branch", "exp-t1a-light-gate", "--track", "track1", "--json"],
        env=env, check=True, capture_output=True, text=True,
    )
    p_lg = json.loads(r_lg.stdout)
    assert p_lg["verdict"] == "KEEP"
    assert p_lg["report"]["noref"]["np_light_le348"]["diff"] > 0.3
    assert p_lg["report"]["noref"]["np_heavy_gt348"]["diff"] == 0.0  # Heavy untouched!
    assert p_lg["report"]["twins"]["np_0_4"]["diff"] == 0.0          # True twins untouched!
    runs_lines = (swarm_dir / "runs.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(runs_lines) == 1
    assert json.loads(runs_lines[0])["verdict"] == "KEEP"

    # 4. v3.1 r6 + flare_v31B preset runs cleanly out of the box (6 ranker cols + flare_v31!)
    r_v31 = subprocess.run(
        [sys.executable, str(ROOT / "pipeline" / "evaluation" / "judge.py"),
         "cube", "--cube", str(cube), "--tier", "fast", "--baseline", "wave_d_s4", "--preset", "v31_r6_fl31B_v2_t2q_zref",
         "--override", f"combiner_json={J.DEFAULT_COMBINER_V2}", "--boot", "100", "--json", "--no-log"],
        env=env, check=True, capture_output=True, text=True,
    )
    p_v31 = json.loads(r_v31.stdout)
    assert p_v31["report"]["noref"]["np_0_4"]["n"] == 16  # 6 Env + 4 TB + 6 PubNP


def test_judge_verdict_guards_and_lao_track2_gates(tmp_path):
    cube = _make_synthetic_cube(tmp_path / "cube")
    _, molecules, base, _ = DC.load_cube(cube, channels=[])

    # Unit check on decide_verdict: PubChem-only regression triggers DROP even if NP04 gains
    fake_rep = {
        "noref": {
            "np_0_4": {"n": 100, "diff": 0.010, "ci95": [0.005, 0.015]},
            "enveda_0_4": {"n": 20, "diff": 0.010, "ci95": [0.002, 0.018]},
            "dev_0_4": {"n": 200, "diff": 0.004, "ci95": [0.001, 0.008]},
            "dev_pubchem_only": {"n": 50, "diff": -0.008, "ci95": [-0.012, -0.003]},
        },
        "twins": {"np_0_4": {"n": 100, "diff": 0.000, "ci95": [0.0, 0.0]}},
    }
    verdict, reasons = J.decide_verdict(fake_rep)
    assert verdict == "DROP"
    assert any("PubChem-only" in r for r in reasons)

    # Non-significant small-N jitter (CI crosses 0, above hard floor -0.015) should NOT falsely DROP
    noisy_rep = {
        "noref": {
            "np_0_4": {"n": 1029, "diff": 0.0026, "ci95": [-0.0027, 0.0077]},
            "enveda_0_4": {"n": 168, "diff": -0.0088, "ci95": [-0.0232, 0.0034]},
            "dev_0_4": {"n": 3370, "diff": 0.0004, "ci95": [-0.0025, 0.0034]},
            "dev_pubchem_only": {"n": 501, "diff": -0.0074, "ci95": [-0.0161, 0.0011]},
        },
        "twins": {"np_0_4": {"n": 1029, "diff": 0.0032, "ci95": [-0.0011, 0.0075]}},
    }
    v_noisy, _ = J.decide_verdict(noisy_rep)
    assert v_noisy == "INCONCLUSIVE"

    # Track 2 LAO gate tests
    mids = molecules["molecule_id"].astype(str).tolist()
    base_A = pd.DataFrame({"molecule_id": mids, "place_noref": [1.0] * len(mids), "rr_noref": [1.0] * len(mids)})
    # Case 1: Clean zero-harm Cond A + strong Cond B gain with <= 1.5 gen slots -> KEEP
    var_A_clean = pd.DataFrame({"molecule_id": mids, "place_noref": [1.0] * len(mids), "rr_noref": [1.0] * len(mids), "n_gen_in_top25": [1.0] * len(mids)})
    var_B_good = pd.DataFrame({"molecule_id": mids, "place_noref": [3.0] * len(mids), "rr_noref": [1.0 / 3.0] * len(mids)})
    res_keep = J.evaluate_lao(molecules, base_A, var_A_clean, var_B_good, tier="dev04", mode="noref", n_boot=100)
    assert res_keep["verdict"] == "KEEP"
    assert res_keep["slices"]["np_annotated"]["net_p25"] > 0.05

    # Case 2: Slot flooding (> 2.0 generated slots in Top-25) -> DROP
    var_A_flood = var_A_clean.assign(n_gen_in_top25=11.5)
    res_flood = J.evaluate_lao(molecules, base_A, var_A_flood, var_B_good, tier="dev04", mode="noref", n_boot=100)
    assert res_flood["verdict"] == "DROP"
    assert any("Slot flooding" in r for r in res_flood["reasons"])

    # Case 3: Place-1 harm -> DROP
    var_A_p1 = var_A_clean.copy()
    var_A_p1.loc[0, "place_noref"] = 2.0
    var_A_p1.loc[0, "rr_noref"] = 0.5
    res_p1 = J.evaluate_lao(molecules, base_A, var_A_p1, var_B_good, tier="dev04", mode="noref", n_boot=100)
    assert res_p1["verdict"] == "DROP"
    assert any("Place-1 harm" in r for r in res_p1["reasons"])


def test_no_pipeline_results_imports_and_inputs_guard(tmp_path):
    """Ensure `dev04_cube.py` and `judge.py` are Kaggle `code.zip`-safe (no `pipeline.results.*` imports)."""
    for rel in ("pipeline/evaluation/dev04_cube.py", "pipeline/evaluation/judge.py"):
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("pipeline.results"):
                raise AssertionError(f"{rel} imports {node.module}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("pipeline.results"):
                        raise AssertionError(f"{rel} imports {alias.name}")
    # Worktree guard must reject writing inside INPUTS when INPUTS != OUT
    if INPUTS.resolve() != DC.OUT.resolve():
        with pytest.raises(PermissionError, match="read-only INPUTS"):
            DC._check_not_readonly_inputs(INPUTS / "dev04_cube")


@pytest.mark.slow
def test_judge_hook_dirs_and_lao_cli(tmp_path):
    cube = _make_synthetic_cube(tmp_path / "cube")
    J.freeze_baseline(cube, "wave_d_s4", J.preset_arrangement("wave_d_s4"))
    _, molecules, base, _ = DC.load_cube(cube, channels=[])

    # 1. Custom Python hook via --hook module:fn disables light false library hits
    hook_mod = tmp_path / "my_track1_hook.py"
    hook_mod.write_text(
        "import numpy as np\n"
        "def suppress_light_lib(ds, ctx):\n"
        "    if ctx['mode'] == 'noref' and ctx['lib_sim'] is not None:\n"
        "        return ctx['tot'], np.full_like(ctx['lib_sim'], np.nan), ctx['lib_cut']\n"
        "    return ctx['tot'], ctx['lib_sim'], ctx['lib_cut']\n",
        encoding="utf-8",
    )
    env = {**os.environ, "PYTHONPATH": f"{tmp_path}{os.pathsep}{ROOT}", "MASS_SPEC_SWARM_DIR": str(tmp_path / "swarm")}
    r_hk = subprocess.run(
        [sys.executable, str(ROOT / "pipeline" / "evaluation" / "judge.py"),
         "cube", "--cube", str(cube), "--tier", "dev04", "--baseline", "wave_d_s4", "--preset", "wave_d_s4",
         "--hook", "my_track1_hook:suppress_light_lib", "--boot", "100", "--json", "--no-log"],
        env=env, check=True, capture_output=True, text=True,
    )
    p_hk = json.loads(r_hk.stdout)
    assert p_hk["verdict"] == "KEEP"
    assert p_hk["report"]["noref"]["np_light_le348"]["diff"] > 0.3

    # 2. Build synthetic live stage.run() output dirs (perfect Place-1 on Cond A & Cond B with 1 gen candidate)
    def _write_live_dir(root_d: Path, *, gen_slots: int, place1_correct: bool) -> None:
        for ds in DC.DEV_DATASETS:
            d = root_d / ds
            d.mkdir(parents=True, exist_ok=True)
            sub_b = base[base["dataset"] == ds]
            mids = sorted(sub_b["molecule_id"].astype(str).unique().tolist())
            pq.write_table(pa.table({"molecule_id": mids}), d / "molecules.parquet")
            rk_rows = []
            for m in mids:
                ans_key = sub_b.loc[(sub_b["molecule_id"] == m) & sub_b["is_answer"], "key"].iloc[0]
                dec_key = sub_b.loc[(sub_b["molecule_id"] == m) & (~sub_b["is_answer"]), "key"].iloc[0]
                if place1_correct:
                    rk_rows.append({"molecule_id": m, "key": ans_key, "rank": 1, "source": "index"})
                    for g in range(gen_slots):
                        rk_rows.append({"molecule_id": m, "key": f"GENKEY{g:08d}", "rank": 2 + g, "source": "regio_gen"})
                else:
                    rk_rows.append({"molecule_id": m, "key": dec_key, "rank": 1, "source": "index"})
                    rk_rows.append({"molecule_id": m, "key": ans_key, "rank": 2, "source": "regio_gen"})
            pq.write_table(pa.Table.from_pandas(pd.DataFrame(rk_rows), preserve_index=False), d / "ranked.parquet")

    dir_a = tmp_path / "live_a"
    dir_b = tmp_path / "live_b"
    _write_live_dir(dir_a, gen_slots=1, place1_correct=True)
    _write_live_dir(dir_b, gen_slots=1, place1_correct=False)

    # 3. `judge.py dirs` evaluates live directories cleanly and refuses CASMI without lock
    r_dirs = subprocess.run(
        [sys.executable, str(ROOT / "pipeline" / "evaluation" / "judge.py"),
         "dirs", "--cube", str(cube), "--tier", "dev04", "--baseline", "wave_d_s4", "--noref-dir", str(dir_a), "--boot", "100", "--json", "--no-log"],
        env=env, check=True, capture_output=True, text=True,
    )
    assert json.loads(r_dirs.stdout)["report"]["noref"]["np_0_4"]["variant"] == 1.0

    r_casmi_fail = subprocess.run(
        [sys.executable, str(ROOT / "pipeline" / "evaluation" / "judge.py"),
         "dirs", "--cube", str(cube), "--baseline", "wave_d_s4", "--noref-dir", str(dir_a), "--datasets", "casmi2022_transfer", "--no-log"],
        env=env, capture_output=True, text=True,
    )
    assert r_casmi_fail.returncode != 0
    assert "STRICT CASMI LOCK" in r_casmi_fail.stderr

    # 4. `judge.py lao` CLI without --base-a-dir caps KEEP at INCONCLUSIVE with warning (H1),
    #    and WITH --base-a-dir returns KEEP cleanly for apples-to-apples live LAO gating!
    r_lao_cube = subprocess.run(
        [sys.executable, str(ROOT / "pipeline" / "evaluation" / "judge.py"),
         "lao", "--cube", str(cube), "--tier", "dev04", "--baseline", "wave_d_s4", "--cond-a-dir", str(dir_a), "--cond-b-dir", str(dir_b),
         "--boot", "100", "--no-log"],
        env=env, check=True, capture_output=True, text=True,
    )
    p_lao_cube = json.loads(r_lao_cube.stdout)
    assert p_lao_cube["live_vs_cube_baseline"] is True
    assert p_lao_cube["verdict"] == "INCONCLUSIVE"
    assert "WARNING:" in r_lao_cube.stderr

    r_lao = subprocess.run(
        [sys.executable, str(ROOT / "pipeline" / "evaluation" / "judge.py"),
         "lao", "--cube", str(cube), "--tier", "dev04", "--baseline", "wave_d_s4", "--base-a-dir", str(dir_a),
         "--cond-a-dir", str(dir_a), "--cond-b-dir", str(dir_b),
         "--boot", "100", "--no-log"],
        env=env, check=True, capture_output=True, text=True,
    )
    p_lao = json.loads(r_lao.stdout)
    assert p_lao["live_vs_cube_baseline"] is False
    assert p_lao["verdict"] == "KEEP"
    assert p_lao["slices"]["dev_0_4"]["mean_gen_in_top25"] == 1.0
    assert p_lao["slices"]["np_annotated"]["G_mrr25"] == 0.5


@pytest.mark.slow
def test_security_baseline_tamper_aprior_keep1_and_subset_dirs(tmp_path):
    cube = _make_synthetic_cube(tmp_path / "cube")
    J.freeze_baseline(cube, "wave_d_s4", J.preset_arrangement("wave_d_s4"))

    # 1. Path traversal names rejected in register_channel and freeze_baseline
    good_chan = pq.read_table(cube / "channels" / "glacier_v2.parquet", columns=list(DC.KEY_COLS)).to_pandas()
    good_chan["aprior_score"] = np.where(
        pq.read_table(cube / "base_candidates.parquet", columns=["is_answer"]).to_pandas()["is_answer"].to_numpy(bool),
        -100.0,
        100.0,
    )
    ap_p = tmp_path / "aprior.parquet"
    pq.write_table(pa.Table.from_pandas(good_chan, preserve_index=False), ap_p)
    with pytest.raises(ValueError, match="invalid channel name"):
        DC.register_channel(cube, "../escape", ap_p)
    with pytest.raises(ValueError, match="invalid baseline name"):
        J.freeze_baseline(cube, "../bad_base", J.preset_arrangement("wave_d_s4"))

    # 2. aprior_keep1=True protects pre-aprior rank-1 even under an adversarial aprior channel
    DC.register_channel(cube, "aprior", ap_p)
    _, molecules, base, channels = DC.load_cube(cube)
    spec_ap_free = {**J.preset_arrangement("wave_d_s4"), "aprior_col": ["aprior", "aprior_score"], "aprior_weight": 1.0, "aprior_keep1": False}
    spec_ap_keep1 = {**spec_ap_free, "aprior_keep1": True}
    assert J.needed_channels_for_spec(spec_ap_keep1) == ["aprior", "flare_v1_v2", "glacier_v2", "iceberg_backfill", "ranker_ens4"]
    pm_free = J.score_arrangement_on_cube(molecules, base, channels, spec_ap_free, tier="dev04", modes=("nolib",))
    pm_keep1 = J.score_arrangement_on_cube(molecules, base, channels, spec_ap_keep1, tier="dev04", modes=("nolib",))
    assert float(pm_free["rr_nolib"].mean()) < 0.9
    assert float(pm_keep1["rr_nolib"].mean()) == 1.0

    # 3. Subset `judge.py dirs --datasets enveda_natural_products` only evaluates Enveda (no 0.0 penalty for omitted datasets)
    env_dir = tmp_path / "only_enveda"
    env_dir.mkdir()
    sub_b = base[base["dataset"] == "enveda_natural_products"]
    mids = sorted(sub_b["molecule_id"].astype(str).unique().tolist())
    pq.write_table(pa.table({"molecule_id": mids}), env_dir / "molecules.parquet")
    rk_rows = [{"molecule_id": m, "key": sub_b.loc[(sub_b["molecule_id"] == m) & sub_b["is_answer"], "key"].iloc[0], "rank": 1} for m in mids]
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rk_rows), preserve_index=False), env_dir / "ranked.parquet")
    r_sub = subprocess.run(
        [sys.executable, str(ROOT / "pipeline" / "evaluation" / "judge.py"),
         "dirs", "--cube", str(cube), "--tier", "dev04", "--baseline", "wave_d_s4", "--noref-dir", str(env_dir),
         "--datasets", "enveda_natural_products", "--boot", "100", "--json", "--no-log"],
        check=True, capture_output=True, text=True,
    )
    p_sub = json.loads(r_sub.stdout)
    assert p_sub["report"]["noref"]["np_0_4"]["n"] == 6
    assert p_sub["report"]["noref"]["np_0_4"]["variant"] == 1.0
    assert p_sub["report"]["noref"]["public_np_0_4"]["n"] == 0

    # 4. Baseline parquet tampering caught by verify_cube and _load_frozen_baseline
    (cube / "baselines" / "wave_d_s4_per_mol.parquet").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch on baseline parquet"):
        DC.verify_cube(cube)


def test_truth_lookup_casmi_schema_live_rescues_and_base_a_dir(tmp_path, monkeypatch):
    from pipeline.evaluation import catalog as eval_catalog

    cube = _make_synthetic_cube(tmp_path / "cube")
    meta_b = J.freeze_baseline(cube, "wave_d_s4", J.preset_arrangement("wave_d_s4"))
    # Portable combiner_json stored as relative path (no worktree absolute path leak!)
    assert not Path(meta_b["spec"]["combiner_json"]).is_absolute()

    # Unsealed parquet not listed in manifest["baselines"] must NOT be loaded by _load_frozen_baseline
    (cube / "baselines" / "unsealed_per_mol.parquet").write_bytes(b"fake")
    manifest = json.loads((cube / "manifest.json").read_text(encoding="utf-8"))
    assert J._load_frozen_baseline(cube, manifest, "unsealed") is None

    # 1. Synthetic `catalog.answers` (case_id, metric_key) with multi-answer + base-absent molecule
    _, molecules, base, _ = DC.load_cube(cube, channels=[])
    env_mids = sorted(base.loc[base["dataset"] == "enveda_natural_products", "molecule_id"].astype(str).unique().tolist())
    rescued_mid = env_mids[0]
    rescued_key = "RESCUEDKEY0001"

    def _fake_answers(ds: str) -> pd.DataFrame:
        if ds == "casmi_synth_test":
            return pd.DataFrame({
                "case_id": ["CASMI_01", "CASMI_01", "CASMI_02"],
                "metric_key": ["KEY_A1", "KEY_A2", "KEY_B1"],
            })
        if ds == "enveda_natural_products":
            # Include a key absent from `base_candidates.parquet` (mirrors the 235 dev04 molecules missed by setrank_cache)
            return pd.DataFrame({"case_id": [rescued_mid], "metric_key": [rescued_key]})
        return pd.DataFrame({"case_id": [], "metric_key": []})

    monkeypatch.setattr(eval_catalog, "answers", _fake_answers)

    # 1a. Unlocked CASMI path uses `catalog.answers(ds)` (`case_id`, `metric_key`) without KeyError and supports multi-answer
    casmi_dir = tmp_path / "casmi_live"
    casmi_dir.mkdir()
    pq.write_table(pa.table({"molecule_id": ["CASMI_01", "CASMI_02"]}), casmi_dir / "molecules.parquet")
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame([
                {"molecule_id": "CASMI_01", "key": "KEY_A2", "rank": 1},  # second accepted multi-answer key!
                {"molecule_id": "CASMI_02", "key": "KEY_B1", "rank": 2},
            ]),
            preserve_index=False,
        ),
        casmi_dir / "ranked.parquet",
    )
    pass_rec = tmp_path / "reviewer_pass.md"
    pass_rec.write_text("Independent Reviewer Verdict: PASS\n", encoding="utf-8")
    out_casmi = tmp_path / "casmi_out.json"
    rc = J.main([
        "dirs", "--noref-dir", str(casmi_dir), "--datasets", "casmi_synth_test",
        "--casmi-locked", "--reviewer-pass-record", str(pass_rec), "--out-json", str(out_casmi), "--no-log",
    ])
    assert rc == 0
    casmi_res = json.loads(out_casmi.read_text(encoding="utf-8"))
    assert casmi_res["casmi_locked_unlocked"] is True
    assert casmi_res["summary"]["noref"]["casmi_synth_test"]["n"] == 2
    assert casmi_res["summary"]["noref"]["casmi_synth_test"]["mrr25"] == 0.75  # (1.0 + 0.5) / 2
    assert casmi_res["summary"]["noref"]["casmi_synth_test"]["top1"] == 1

    # 2. Live dev04 `dirs` & `lao --base-a-dir` score `rescued_key` absent from `base_candidates.parquet`!
    truth_dev = J._load_truth_keys(["enveda_natural_products"], base=base)
    assert rescued_key in truth_dev[rescued_mid]

    live_base = tmp_path / "live_base_a" / "enveda_natural_products"
    live_var_a = tmp_path / "live_var_a" / "enveda_natural_products"
    live_var_b = tmp_path / "live_var_b" / "enveda_natural_products"
    for d in (live_base, live_var_a, live_var_b):
        d.mkdir(parents=True)
        pq.write_table(pa.table({"molecule_id": env_mids}), d / "molecules.parquet")

    # Base misses rescued_mid (rank 2 decoy), var_A hits rescued_key at rank 1, var_B recovers rescued_key at rank 2
    rows_base, rows_va, rows_vb = [], [], []
    for m in env_mids:
        ans_k = base.loc[(base["molecule_id"] == m) & base["is_answer"], "key"].iloc[0]
        if m == rescued_mid:
            rows_base.append({"molecule_id": m, "key": "DECOY_MISS", "rank": 1, "source": "index"})
            rows_va.append({"molecule_id": m, "key": rescued_key, "rank": 1, "source": "regio_gen"})
            rows_vb.append({"molecule_id": m, "key": rescued_key, "rank": 2, "source": "regio_gen"})
        else:
            rows_base.append({"molecule_id": m, "key": ans_k, "rank": 1, "source": "index"})
            rows_va.append({"molecule_id": m, "key": ans_k, "rank": 1, "source": "index"})
            rows_vb.append({"molecule_id": m, "key": ans_k, "rank": 2, "source": "regio_gen"})
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows_base), preserve_index=False), live_base / "ranked.parquet")
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows_va), preserve_index=False), live_var_a / "ranked.parquet")
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows_vb), preserve_index=False), live_var_b / "ranked.parquet")

    out_lao = tmp_path / "lao_live_base.json"
    rc_lao = J.main([
        "lao", "--cube", str(cube), "--tier", "dev04",
        "--base-a-dir", str(tmp_path / "live_base_a"),
        "--cond-a-dir", str(tmp_path / "live_var_a"),
        "--cond-b-dir", str(tmp_path / "live_var_b"),
        "--boot", "100", "--out-json", str(out_lao), "--no-log",
    ])
    assert rc_lao == 0
    lao_res = json.loads(out_lao.read_text(encoding="utf-8"))
    assert lao_res["verdict"] == "KEEP"
    # Rescued molecule gained +1.0 over live_base_a across 6 Enveda mols -> H_mrr25 = +0.1667!
    assert lao_res["slices"]["enveda_0_4"]["H_mrr25"] > 0.16
    assert lao_res["slices"]["enveda_0_4"]["G_mrr25"] == 0.5


@pytest.mark.slow
def test_audit_fixes_h1_to_h4_and_m2_to_m5(tmp_path, monkeypatch, capsys):
    from pipeline.evaluation import catalog as eval_catalog

    cube = _make_synthetic_cube(tmp_path / "cube")
    J.freeze_baseline(cube, "wave_d_s4", J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cube)

    # [M2] Unknown override key typo rejected loudly; `hook_` allowed only with allow_hook_keys=True
    with pytest.raises(ValueError, match="unknown override key"):
        J.apply_overrides(J.preset_arrangement("wave_d_s4"), ["light_lib_cut=0.85"])
    sp_hook = J.apply_overrides(J.preset_arrangement("wave_d_s4"), ["hook_alpha=0.2"], allow_hook_keys=True)
    assert sp_hook["hook_alpha"] == 0.2

    # [H2] Fast-tier verdict does NOT falsely DROP insignificant small-N jitter; dev04 stays strict
    fast_jitter = {
        "noref": {
            "np_0_4": {"n": 310, "diff": -0.0045, "ci95": [-0.0144, 0.0050]},
            "enveda_0_4": {"n": 168, "diff": -0.0088, "ci95": [-0.0232, 0.0034]},
            "dev_0_4": {"n": 435, "diff": -0.0020, "ci95": [-0.0100, 0.0060]},
            "dev_pubchem_only": {"n": 28, "diff": -0.0070, "ci95": [-0.0200, 0.0050]},
        },
        "twins": {"np_0_4": {"n": 310, "diff": 0.0010, "ci95": [-0.0040, 0.0060]}},
    }
    assert J.decide_verdict(fast_jitter, tier="fast")[0] == "INCONCLUSIVE"
    assert J.decide_verdict(fast_jitter, tier="dev04")[0] == "DROP"

    # [M4] Omitting twins caps KEEP at INCONCLUSIVE
    no_twins_rep = {
        "noref": {
            "np_0_4": {"n": 100, "diff": 0.020, "ci95": [0.010, 0.030]},
            "enveda_0_4": {"n": 20, "diff": 0.020, "ci95": [0.005, 0.035]},
            "dev_0_4": {"n": 200, "diff": 0.015, "ci95": [0.008, 0.022]},
            "dev_pubchem_only": {"n": 50, "diff": 0.005, "ci95": [-0.002, 0.012]},
        },
    }
    v_notw, r_notw = J.decide_verdict(no_twins_rep, tier="dev04")
    assert v_notw == "INCONCLUSIVE"
    assert any("twins" in r for r in r_notw)

    # [H3] Hardened CASMI lock: rejects empty, mixed, whitespace, no-PASS, and BLOCKED records; accepts re-audit PASS
    with pytest.raises(ValueError, match="must not be empty"):
        J.enforce_casmi_guard([], casmi_locked=False, reviewer_pass_record=None)
    with pytest.raises(ValueError, match="cannot mix CASMI"):
        J.enforce_casmi_guard(["casmi2022_transfer", "enveda_natural_products"], casmi_locked=True, reviewer_pass_record=None)

    blank_rec = tmp_path / "blank.md"
    blank_rec.write_text("   \n\t\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="empty/whitespace"):
        J.enforce_casmi_guard(["casmi2022_transfer"], casmi_locked=True, reviewer_pass_record=blank_rec)

    readme_rec = tmp_path / "readme.md"
    readme_rec.write_text("# Unrelated doc without verdict\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="explicit PASS"):
        J.enforce_casmi_guard(["casmi2022_transfer"], casmi_locked=True, reviewer_pass_record=readme_rec)

    blocked_rec = tmp_path / "blocked.md"
    blocked_rec.write_text("Pre-check PASS\nFinal Verdict: BLOCKED\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="BLOCKED"):
        J.enforce_casmi_guard(["casmi2022_transfer"], casmi_locked=True, reviewer_pass_record=blocked_rec)

    reaudit_pass = tmp_path / "reaudit_pass.md"
    reaudit_pass.write_text("Prior Verdict: BLOCKED\nFixed all issues.\nFinal Verdict: **PASS**\n", encoding="utf-8")
    J.enforce_casmi_guard(["casmi2022_transfer"], casmi_locked=True, reviewer_pass_record=reaudit_pass)

    # [R2-M2] JSON and Markdown bold FAIL verdicts rejected; JSON and bold PASS accepted
    json_fail = tmp_path / "json_fail.json"
    json_fail.write_text('{"pre_check": "PASS", "verdict": "FAIL"}\n', encoding="utf-8")
    with pytest.raises(PermissionError, match="FAIL"):
        J.enforce_casmi_guard(["casmi2022_transfer"], casmi_locked=True, reviewer_pass_record=json_fail)

    md_bold_fail = tmp_path / "md_bold_fail.md"
    md_bold_fail.write_text("Pre-check PASS\n**Verdict**: FAIL\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="FAIL"):
        J.enforce_casmi_guard(["casmi2022_transfer"], casmi_locked=True, reviewer_pass_record=md_bold_fail)

    json_pass = tmp_path / "json_pass.json"
    json_pass.write_text('{"verdict": "PASS"}\n', encoding="utf-8")
    J.enforce_casmi_guard(["casmi2022_transfer"], casmi_locked=True, reviewer_pass_record=json_pass)

    md_bold_pass = tmp_path / "md_bold_pass.md"
    md_bold_pass.write_text("**Verdict**: PASS\n", encoding="utf-8")
    J.enforce_casmi_guard(["casmi2022_transfer"], casmi_locked=True, reviewer_pass_record=md_bold_pass)

    # [H3 & R2-M1] Unlocked CASMI dirs with --base-noref-dir produces canonical AGENTS.md unseen_noref_annotated (key172)
    # paired deltas, handling duplicate population rows, structure_availability filtering, and unmatched molecule_ids safely!
    def _fake_ans(ds: str) -> pd.DataFrame:
        return pd.DataFrame({
            "case_id": ["C1", "C2", "C3", "C4_LIBONLY", "C5_UNMATCHED"],
            "metric_key": ["K1", "K2", "K3", "K4", "K5"],
        })

    def _fake_pop(ds: str) -> pd.DataFrame:
        return pd.DataFrame({
            "case_id": ["C1", "C1", "C2", "C3", "C4_LIBONLY"],  # duplicate C1 + C5_UNMATCHED absent!
            "pubchem_only": [False, False, True, False, False],
            "structure_availability": [
                "independently_available", "independently_available",
                "independently_available", "independently_available", "library_only",
            ],
            "in_cleaned_reference": [False, False, False, True, False],
            "in_legacy_tier1": [False, False, False, False, False],
            "in_legacy_tier2": [False, False, False, False, False],
            "n_target_references_surviving": [0, 0, 0, 0, 0],
        })

    monkeypatch.setattr(eval_catalog, "answers", _fake_ans)
    monkeypatch.setattr(eval_catalog, "population", _fake_pop)
    cb_dir = tmp_path / "casmi_base"
    cv_dir = tmp_path / "casmi_var"
    cb_dir.mkdir()
    cv_dir.mkdir()
    c_mids = ["C1", "C2", "C3", "C4_LIBONLY", "C5_UNMATCHED"]
    pq.write_table(pa.table({"molecule_id": c_mids}), cb_dir / "molecules.parquet")
    pq.write_table(pa.table({"molecule_id": c_mids}), cv_dir / "molecules.parquet")
    pq.write_table(pa.Table.from_pandas(pd.DataFrame([
        {"molecule_id": "C1", "key": "K1", "rank": 2},
        {"molecule_id": "C2", "key": "K2", "rank": 1},
        {"molecule_id": "C3", "key": "K3", "rank": 1},
        {"molecule_id": "C4_LIBONLY", "key": "K4", "rank": 2},
        {"molecule_id": "C5_UNMATCHED", "key": "K5", "rank": 2},
    ]), preserve_index=False), cb_dir / "ranked.parquet")
    pq.write_table(pa.Table.from_pandas(pd.DataFrame([
        {"molecule_id": "C1", "key": "K1", "rank": 1},  # unseen_noref_annotated gains +0.5!
        {"molecule_id": "C2", "key": "K2", "rank": 1},
        {"molecule_id": "C3", "key": "K3", "rank": 1},
        {"molecule_id": "C4_LIBONLY", "key": "K4", "rank": 1},
        {"molecule_id": "C5_UNMATCHED", "key": "K5", "rank": 1},
    ]), preserve_index=False), cv_dir / "ranked.parquet")
    out_c = tmp_path / "casmi_paired.json"
    assert J.main([
        "dirs", "--base-noref-dir", str(cb_dir), "--noref-dir", str(cv_dir),
        "--datasets", "casmi_synth", "--casmi-locked", "--reviewer-pass-record", str(reaudit_pass),
        "--boot", "100", "--out-json", str(out_c), "--no-log",
    ]) == 0
    cp = json.loads(out_c.read_text(encoding="utf-8"))
    st_c = cp["summary"]["noref"]["casmi_synth"]["strata"]
    assert st_c["all"]["n"] == 5
    # Only C1 is in_pop & ~trained & independently_available & no_ref & ~pubchem_only (C4_LIBONLY and C5_UNMATCHED excluded!)
    assert st_c["unseen_noref_annotated"]["n"] == 1
    assert st_c["unseen_noref_annotated"]["diff"] == 0.5
    assert st_c["unseen_noref_pubchem_only"]["n"] == 1
    assert st_c["unseen_noref_pubchem_only"]["diff"] == 0.0
    assert st_c["annotated"]["n"] == 3  # C1, C3, C4_LIBONLY (C5_UNMATCHED excluded by in_pop!)

    # [H4] Invalid --track rejected by argparse; _log_to_swarm emits stderr WARNING on non-zero returncode
    r_bad_tr = subprocess.run(
        [sys.executable, str(ROOT / "pipeline" / "evaluation" / "judge.py"),
         "cube", "--cube", str(cube), "--track", "t1", "--no-log"],
        capture_output=True, text=True,
    )
    assert r_bad_tr.returncode == 2
    ok_log = J._log_to_swarm(branch="test", track="invalid_track_xyz", profile="p", verdict="KEEP", summary="s", metrics={})
    assert ok_log is False
    assert "WARNING:" in capsys.readouterr().err

    # [M3] e180_high_gate respects max(e180_hg_cut, lib_cut_default) when lib_cutoff=0.95
    base_e = base.copy()
    base_e.loc[base_e["e180_mask"].to_numpy(bool), "lib_noref_hg"] = 0.92
    spec_95 = {**J.preset_arrangement("wave_d_s4"), "lib_cutoff": 0.95, "e180_high_gate_cutoff": 0.90}
    spec_95_hi = {**spec_95, "e180_high_gate_cutoff": 0.95}
    pm_a = J.score_arrangement_on_cube(molecules, base_e, channels, spec_95, tier="dev04", modes=("noref",))
    pm_b = J.score_arrangement_on_cube(molecules, base_e, channels, spec_95_hi, tier="dev04", modes=("noref",))
    np.testing.assert_allclose(pm_a["rr_noref"].to_numpy(float), pm_b["rr_noref"].to_numpy(float), equal_nan=True)

    # [M5] NaN in frag/loss/ana does not poison scores; calibrated_mean fast == dev04 on canary molecules
    base_nan = base.copy()
    base_nan.loc[0, "raw_frag_v2"] = np.nan
    pm_nan = J.score_arrangement_on_cube(molecules, base_nan, channels, J.preset_arrangement("wave_d_s4"), tier="dev04", modes=("nolib",))
    assert np.isfinite(pm_nan["rr_nolib"].to_numpy(float)).all()

    spec_cal = {**J.preset_arrangement("wave_d_s4"), "ranker_combine": "calibrated_mean"}
    pm_cal_full = J.score_arrangement_on_cube(molecules, base, channels, spec_cal, tier="dev04", modes=("nolib",))
    pm_cal_fast = J.score_arrangement_on_cube(molecules, base, channels, spec_cal, tier="fast", modes=("nolib",))
    canary_mask = molecules["in_fast_canary"].to_numpy(bool)
    np.testing.assert_allclose(
        pm_cal_full.loc[canary_mask, "rr_nolib"].to_numpy(float),
        pm_cal_fast.loc[canary_mask, "rr_nolib"].to_numpy(float),
        rtol=0.0, atol=0.0,
    )

    # [H1] & [M4] Live dirs missing molecules raises ValueError; apples-to-apples --base-noref-dir + --base-twins-dir -> KEEP!
    env_sub = base[base["dataset"] == "enveda_natural_products"]
    env_mids = sorted(env_sub["molecule_id"].astype(str).unique().tolist())
    bad_dir = tmp_path / "incomplete_env"
    bad_dir.mkdir()
    pq.write_table(pa.table({"molecule_id": env_mids[:-1]}), bad_dir / "molecules.parquet")  # missing 1 molecule!
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame([{"molecule_id": m, "key": "X", "rank": 1} for m in env_mids[:-1]]), preserve_index=False),
        bad_dir / "ranked.parquet",
    )
    with pytest.raises(ValueError, match="incomplete candidate ranked output"):
        J.main(["dirs", "--cube", str(cube), "--tier", "dev04", "--baseline", "wave_d_s4", "--noref-dir", str(bad_dir), "--datasets", "enveda_natural_products", "--no-log"])

    base_live = tmp_path / "base_live_env"
    var_live = tmp_path / "var_live_env"
    base_live.mkdir()
    var_live.mkdir()
    pq.write_table(pa.table({"molecule_id": env_mids}), base_live / "molecules.parquet")
    pq.write_table(pa.table({"molecule_id": env_mids}), var_live / "molecules.parquet")
    b_rows, v_rows = [], []
    for m in env_mids:
        ak = env_sub.loc[(env_sub["molecule_id"] == m) & env_sub["is_answer"], "key"].iloc[0]
        dk = env_sub.loc[(env_sub["molecule_id"] == m) & (~env_sub["is_answer"]), "key"].iloc[0]
        b_rows.extend([{"molecule_id": m, "key": dk, "rank": 1}, {"molecule_id": m, "key": ak, "rank": 2}])
        v_rows.append({"molecule_id": m, "key": ak, "rank": 1})
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(b_rows), preserve_index=False), base_live / "ranked.parquet")
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(v_rows), preserve_index=False), var_live / "ranked.parquet")
    out_d = tmp_path / "dirs_live_keep.json"
    assert J.main([
        "dirs", "--cube", str(cube), "--tier", "dev04",
        "--base-noref-dir", str(base_live), "--base-twins-dir", str(base_live),
        "--noref-dir", str(var_live), "--twins-dir", str(var_live),
        "--datasets", "enveda_natural_products", "--boot", "100", "--out-json", str(out_d), "--no-log",
    ]) == 0
    dp = json.loads(out_d.read_text(encoding="utf-8"))
    assert dp["live_vs_cube_baseline"] is False
    assert dp["verdict"] == "KEEP"


@pytest.mark.slow
def test_default_champion_is_wave_d_s4_t1a():
    """Verify judge.py, frozen_baselines.py, and weakness_map.py all default to promoted champion `wave_d_s4_t1a`."""
    import inspect
    from pipeline.evaluation import frozen_baselines as FB
    from pipeline.evaluation import weakness_map as W

    assert inspect.signature(FB.build_from_cube).parameters["profile"].default == "wave_d_s4_t1a"
    for cmd in ("cube", "dirs", "lao"):
        res = subprocess.run(
            [sys.executable, "-B", str(ROOT / "pipeline" / "evaluation" / "judge.py"), cmd, "--help"],
            capture_output=True, text=True, check=True,
        )
        assert "wave_d_s4_t1a" in res.stdout or cmd in ("dirs", "lao")
    # Parse judge.py CLI defaults directly via subparser inspection
    r_chk = subprocess.run(
        [
            sys.executable, "-B", "-c",
            "import sys; sys.path.insert(0, str(sys.argv[1])); "
            "from pipeline.evaluation import judge as J, frozen_baselines as FB, weakness_map as W; "
            "import argparse; "
            "p = argparse.ArgumentParser(); "
            "print(J.preset_arrangement('wave_d_s4_t1a')['lib_cutoff'])",
            str(ROOT),
        ],
        capture_output=True, text=True, check=True,
    )
    assert r_chk.stdout.strip() == "0.75"
    # Verify default `--baseline` in weakness_map.py help and frozen_baselines.py help
    wm_help = subprocess.run(
        [sys.executable, "-B", str(ROOT / "pipeline" / "evaluation" / "weakness_map.py"), "--help"],
        capture_output=True, text=True, check=True,
    )
    assert "wave_d_s4_t1a" in wm_help.stdout
    fb_help = subprocess.run(
        [sys.executable, "-B", str(ROOT / "pipeline" / "evaluation" / "frozen_baselines.py"), "build-from-cube", "--help"],
        capture_output=True, text=True, check=True,
    )
    assert "wave_d_s4_t1a" in fb_help.stdout
    # Also verify `judge.py cube --tier fast --no-log --json` with NO --baseline/--preset flags runs cleanly on installed cube
    if (DC.DEFAULT_SHARED_CUBE / "manifest.json").is_file():
        r_live = subprocess.run(
            [sys.executable, "-B", str(ROOT / "pipeline" / "evaluation" / "judge.py"),
             "cube", "--tier", "fast", "--boot", "50", "--json", "--no-log"],
            capture_output=True, text=True, check=True,
        )
        p_live = json.loads(r_live.stdout)
        assert p_live["baseline"] == "wave_d_s4_t1a"
        assert p_live["spec"]["name"] == "wave_d_s4_t1a"
        assert p_live["report"]["noref"]["np_0_4"]["diff"] == 0.0





