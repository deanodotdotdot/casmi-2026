"""Unit tests for Track O6 (`pipeline/big1d_lift/`): all 7 pre-GPU audit findings + core modules."""
from __future__ import annotations

import inspect
import json
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pandas as pd
import pytest

from pipeline import colab_client as CC
from pipeline.big1d_lift import common as C
from pipeline.big1d_lift import launch_colab_lift as L
from pipeline.big1d_lift import sampler as S
from pipeline.big1d_lift import score_lift as SC
from pipeline.big1d_lift import tokenizer as T
from pipeline.results import summary_registry as SR

pytestmark = pytest.mark.slow

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "w16_o6_big1d_lift"


def test_remote_read_guard_blocks_forbidden_paths() -> None:
    guard = C.RemoteReadGuard()
    guard.check("/tmp/eval_pack_nonsealed/rows.parquet")
    assert guard.casmi_files_read == 0
    assert guard.sealed_1_3_read == 0

    for bad in (
        "/data/casmi2022/queries.parquet",
        "/data/sealed_1_3/rows.parquet",
        "/repo/legacy-pipeline/benchmark/frozen/final_slice_t1.txt",
        "/build/eval_truth.parquet",
        "/tmp/answer_table.json",
    ):
        with pytest.raises(PermissionError):
            guard.check(bad)
    assert guard.casmi_files_read >= 1
    assert guard.sealed_1_3_read >= 1
    assert guard.summary()["n_blocked_paths"] == 5


def test_parse_arm_and_row_seed_determinism() -> None:
    a1 = S.parse_arm("t1.0")
    assert (a1.temperature, a1.top_p, a1.spectrum_blind) == (1.0, 1.0, False)
    a2 = S.parse_arm("blind_t1.0_p0.95")
    assert (a2.temperature, a2.top_p, a2.spectrum_blind) == (1.0, 0.95, True)
    with pytest.raises(ValueError):
        S.parse_arm("invalid_arm")

    s_norm = S.row_seed(20261207, 140, "C20H24O5", False)
    s_norm2 = S.row_seed(20261207, 140, "C20H24O5", False)
    s_blind = S.row_seed(20261207, 140, "C20H24O5", True)
    assert s_norm == s_norm2
    assert s_norm != s_blind
    assert 0 <= s_norm < (1 << 63)


def test_tokenizer_formula_roundtrip() -> None:
    counts = T.parse_formula("C15H10O6")
    assert counts is not None
    assert T.formula_string(counts) == "C15H10O6"
    assert abs(T.rdbe(counts) - 11.0) < 1e-6
    assert T.parse_formula("C6H5B") is None
    assert T.parse_formula("C6H6+") is None


def test_comp_key_rank_tautomer_dedup_regression() -> None:
    """Finding #5 regression: CC(=O)C and C=C(O)C share one competition key, so CCC=O MUST be rank 2 (not 3)."""
    cache = SC.CompKeyCache()
    cands = [
        {"smiles": "CC(=O)C"},  # acetone
        {"smiles": "C=C(O)C"},  # propen-2-ol (keto-enol tautomer of acetone)
        {"smiles": "CCC=O"},    # propanal (truth)
    ]
    assert cache.comp("CC(=O)C") == cache.comp("C=C(O)C")
    assert cache.comp("CC(=O)C") != cache.comp("CCC=O")

    # Fast element-graph prefilter path (no exclusions)
    r_fast, _ = SC.comp_key_rank(cands, "CCC=O", SC.CompKeyCache())
    assert r_fast == 2.0

    # Exclusion-active path
    r_excl, _ = SC.comp_key_rank(cands, "CCC=O", SC.CompKeyCache(), protected_keys={"DUMMYKEY123456"})
    assert r_excl == 2.0

    # Post-GPU R1 regression: stereo truth vs stereo-free tautomer candidate must share element_graph and hit rank 1!
    truth_stereo = "C[C@H](O)C(=O)C"
    cand_taut = "CC(O)=C(O)C"
    assert SC.element_graph(truth_stereo) == SC.element_graph(cand_taut)
    assert SC.CompKeyCache().comp(truth_stereo) == SC.CompKeyCache().comp(cand_taut) == "ROWKJAVDOGWPAT"
    r_st_fast, _ = SC.comp_key_rank([{"smiles": cand_taut}], truth_stereo, SC.CompKeyCache())
    assert r_st_fast == 1.0
    r_st_prot, _ = SC.comp_key_rank([{"smiles": cand_taut}], truth_stereo, SC.CompKeyCache(), protected_keys=C.load_protected_keys())
    assert r_st_prot == 1.0


def test_exclusions_applied_in_ranking_and_seed_export(tmp_path: Path) -> None:
    """Finding #3 regression: protected_keys and excluded_keys MUST reject matching candidates in both ranking & export."""
    cache = SC.CompKeyCache()
    ck_acetone = cache.comp("CC(=O)C")
    ck_methox = cache.comp("COC")
    assert ck_acetone is not None and ck_methox is not None

    cands = [
        {"query_id": 7, "formula": "C3H6O", "formula_rank": 1, "ik14": "IK1", "smiles": "CC(=O)C", "gen_score": -0.1, "logp_lse": -0.1, "n_draws": 3},
        {"query_id": 7, "formula": "C3H6O", "formula_rank": 1, "ik14": "IK2", "smiles": "COC", "gen_score": -0.2, "logp_lse": -0.2, "n_draws": 2},
        {"query_id": 7, "formula": "C3H6O", "formula_rank": 1, "ik14": "IK3", "smiles": "CCC=O", "gen_score": -0.3, "logp_lse": -0.3, "n_draws": 1},
        {"query_id": 7, "formula": "C3H6O", "formula_rank": 1, "ik14": "IK4", "smiles": "C[C@H](O)C", "gen_score": -0.4, "logp_lse": -0.4, "n_draws": 1},
    ]

    # Ranking: acetone is protected, COC is excluded -> CCC=O rises to rank 1!
    rej: dict[str, int] = {}
    r_ck, _ = SC.comp_key_rank(
        cands,
        "CCC=O",
        SC.CompKeyCache(),
        protected_keys={ck_acetone},
        excluded_keys={ck_methox},
        rejection_stats=rej,
    )
    assert r_ck == 1.0
    assert rej["protected_rejected"] == 1
    assert rej["excluded_rejected"] == 1

    # Seed export: acetone rejected (protected), COC rejected (excluded), stereo dropped -> only CCC=O survives!
    seeds_path = tmp_path / "seeds.parquet"
    info = SC.export_round0_seeds(
        {7: cands},
        seeds_path,
        max_per_query=10,
        protected_keys={ck_acetone},
        excluded_keys_by_q={7: {ck_methox}},
    )
    assert info["n_seeds"] == 1
    assert info["n_protected_rejected"] == 1
    assert info["n_excluded_rejected"] == 1
    assert info["n_stereo_dropped"] == 1
    sdf = pd.read_parquet(seeds_path)
    assert list(sdf["smiles"]) == ["CCC=O"]
    assert ck_acetone not in set(sdf["competition_key"])
    assert ck_methox not in set(sdf["competition_key"])

    # Missing exclusion file must raise FileNotFoundError (never silently return {})
    with pytest.raises(FileNotFoundError):
        C.load_excluded_keys(tmp_path / "missing_excluded_keys.parquet")

    # Missing exclusion manifest must raise FileNotFoundError
    p_noman = tmp_path / "no_manifest.parquet"
    pd.DataFrame([{"query_id": 7, "key": ck_methox}]).to_parquet(p_noman, index=False)
    with pytest.raises(FileNotFoundError):
        C.load_excluded_keys(p_noman)

    # Tampered parquet (empty table or removed query rows) vs manifest SHA-256 must raise ValueError
    p_good = tmp_path / "good_excl.parquet"
    pd.DataFrame([{"query_id": 7, "key": ck_methox}]).to_parquet(p_good, index=False)
    m_good = tmp_path / "good_excl_manifest.json"
    C.dump_json(
        m_good,
        {
            "parquet_sha256": C.sha256_file(p_good),
            "n_excluded_pairs_total": 1,
            "covered_query_ids": [7],
            "per_query_counts": {"7": 1},
        },
    )
    loaded_map, loaded_cov = C.load_excluded_keys(p_good, m_good)
    assert loaded_cov == {7} and ck_methox in loaded_map[7]

    # Overwrite parquet with empty table while keeping old manifest -> SHA-256 mismatch -> ValueError
    pd.DataFrame(columns=["query_id", "key"]).to_parquet(p_good, index=False)
    with pytest.raises(ValueError):
        C.load_excluded_keys(p_good, m_good)

    # Missing coverage for an exported query must raise ValueError
    with pytest.raises(ValueError):
        SC.export_round0_seeds(
            {999: cands},
            tmp_path / "seeds_uncovered.parquet",
            protected_keys={ck_acetone},
            excluded_keys_by_q={7: {ck_methox}},
        )


def test_score_lift_rdkit_postprocess() -> None:
    raw_rows = [
        {
            "query_id": 1,
            "formula": "C2H6O",
            "arm": "t1.0",
            "n_draws": 4,
            "spellings": ["CCO", "OCC", "COC", "C(C", "CC"],
            "draw_spell": [0, 1, 2, 3],
            "spell_logp": [-1.0, -1.2, -2.0, -3.0, -4.0],
            "spell_logq": [-1.0, -1.2, -2.0, -3.0, -4.0],
            "spell_ntok": [4, 4, 4, 4, 3],
        }
    ]
    cands, draws = SC.process_raw_rows_batch(raw_rows)
    assert len(draws) == 1
    assert draws[0]["n_parse_fail"] == 1
    assert draws[0]["n_formula_mismatch"] == 1
    assert len(cands) == 2


def test_cluster_bootstrap_diff() -> None:
    a = np.array([1.0, 1.0, 0.0, 1.0])
    b = np.array([0.0, 0.0, 0.0, 1.0])
    res = SC.cluster_bootstrap_diff(a, b, ["c1", "c2", "c3", "c4"], n_boot=200)
    assert res["diff"] == pytest.approx(0.5)
    assert res["a_only"] == 2
    assert res["b_only"] == 0
    assert res["union_n"] == 3


def _make_synthetic_o6_inputs(base_dir: Path) -> dict[str, Path]:
    """Build hermetic synthetic upload inputs & integrity manifests under tmp_path."""
    import numpy as np
    from pipeline.evaluation.boardsim_ac_data import cluster_is_sealed

    cid = next(f"synthetic_nonsealed_{i}" for i in range(1000) if not cluster_is_sealed(f"synthetic_nonsealed_{i}"))
    pack_dir = base_dir / "eval_pack_nonsealed"
    pack_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"query_id": [1], "cluster_id": [cid]}).to_parquet(
        pack_dir / "queries.parquet", index=False
    )
    pd.DataFrame({"query_id": [1], "formula": ["C10H12O2"]}).to_parquet(
        pack_dir / "rows.parquet", index=False
    )
    np.savez(pack_dir / "spectra.npz", mz=np.array([100.0], dtype=np.float32))
    pack_man = {
        "contains_answers": False,
        "casmi_files_read": 0,
        "sealed_1_3_rows_selected": 0,
        "files": {
            fn: {"sha256": C.sha256_file(pack_dir / fn)}
            for fn in ("rows.parquet", "queries.parquet", "spectra.npz")
        },
    }
    pack_man_p = pack_dir / "manifest.json"
    pack_man_p.write_text(json.dumps(pack_man), encoding="utf-8")

    ckpt_p = base_dir / "ckpt_best_val_lift.pt"
    ckpt_p.write_bytes(b"synthetic-ckpt")
    prio_p = base_dir / "priority_nonsealed.json"
    prio_p.write_text(json.dumps({"query_ids": [1]}), encoding="utf-8")
    stages_p = base_dir / "stages.json"
    stages_p.write_text(json.dumps({"stages": []}), encoding="utf-8")
    iman_p = base_dir / "inputs_manifest_nonsealed.json"
    iman_p.write_text(
        json.dumps(
            {
                "ckpts": {"best_val_lift": {"slim_ckpt": {"sha256": C.sha256_file(ckpt_p)}}},
                "priority": {"sha256": C.sha256_file(prio_p)},
                "stages": {"sha256": C.sha256_file(stages_p)},
                "packs": {
                    "nonsealed_shipped_top3": {
                        "files": {"manifest.json": C.sha256_file(pack_man_p)}
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return {
        "ckpt": ckpt_p,
        "eval_pack": pack_dir,
        "priority": prio_p,
        "stages": stages_p,
        "inputs_manifest": iman_p,
    }


def test_manifest_missing_or_unverified_fails_hard(tmp_path: Path) -> None:
    """Finding #6 regression: missing inputs_manifest.json or missing hash must abort hard."""
    syn = _make_synthetic_o6_inputs(tmp_path / "syn_inputs")
    with pytest.raises(FileNotFoundError):
        L.collect_and_verify_uploads(
            ckpt_path=syn["ckpt"],
            eval_pack_dir=syn["eval_pack"],
            priority_path=syn["priority"],
            stages_path=syn["stages"],
            inputs_manifest_path=tmp_path / "does_not_exist.json",
        )

    # Manifest with missing priority hash must raise ValueError
    bad_man = tmp_path / "bad_inputs_manifest.json"
    bad_man.write_text(
        json.dumps({"ckpts": {"best_val_lift": {"slim_ckpt": {"sha256": C.sha256_file(syn["ckpt"])}}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        L.collect_and_verify_uploads(
            ckpt_path=syn["ckpt"],
            eval_pack_dir=syn["eval_pack"],
            priority_path=syn["priority"],
            stages_path=syn["stages"],
            inputs_manifest_path=bad_man,
        )


def test_reviewer_gate_rejects_short_sha_and_overridden_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Finding #7 / R2-Finding #3 regression: require exact final-line 'VERDICT: PASS' + explicit reviewed HEAD binding."""
    fake_head = "095bd25fb26062b90219e7df897747dc121f7c58"
    old_sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"

    def fake_check_output(cmd, text=True):
        if "rev-parse" in cmd:
            return fake_head + "\n"
        return ""  # clean tree

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)

    # 1. Short ambiguous commit "0" in JSON -> REJECT
    rec_short = tmp_path / "rev_short.json"
    rec_short.write_text(json.dumps({"verdict": "PASS", "commit": "0"}), encoding="utf-8")
    with pytest.raises(SystemExit):
        L.verify_reviewer_pass_record(rec_short)

    # 2. Earlier PASS followed by final BLOCKED -> REJECT
    rec_blocked = tmp_path / "rev_blocked.txt"
    rec_blocked.write_text(f"Audited {fake_head}\nVERDICT: PASS\nWait, found bug:\nVERDICT: BLOCKED\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        L.verify_reviewer_pass_record(rec_blocked)

    # 3. PASS followed by trailing non-blank warning line -> REJECT
    rec_trailing = tmp_path / "rev_trailing.txt"
    rec_trailing.write_text(f"Audited {fake_head}\nVERDICT: PASS\nUnresolved High finding: do not allocate\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        L.verify_reviewer_pass_record(rec_trailing)

    # 4. Audited OLD_SHA while mentioning HEAD only as unreviewed -> REJECT
    rec_unrev = tmp_path / "rev_unrev.txt"
    rec_unrev.write_text(f"Audited {old_sha}\nNote: {fake_head} is unreviewed.\nVERDICT: PASS\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        L.verify_reviewer_pass_record(rec_unrev)

    # 5. Valid explicit REVIEWED_COMMIT + exact final-line VERDICT: PASS -> ACCEPT
    rec_explicit = tmp_path / "rev_explicit.txt"
    rec_explicit.write_text(f"REVIEWED_COMMIT: {fake_head}\nAll checks passed.\nVERDICT: PASS\n", encoding="utf-8")
    out_exp = L.verify_reviewer_pass_record(rec_explicit)
    assert out_exp["verdict"] == "PASS"
    assert out_exp["head"] == fake_head

    # 6. Valid Audited <HEAD> first line + exact final-line VERDICT: PASS -> ACCEPT
    rec_ok = tmp_path / "rev_ok.txt"
    rec_ok.write_text(f"Audited commit {fake_head}.\nAll checks passed.\nVERDICT: PASS\n", encoding="utf-8")
    out = L.verify_reviewer_pass_record(rec_ok)
    assert out["verdict"] == "PASS"
    assert out["head"] == fake_head

    # 7. JSON objects (including with warning key) are REJECTED (single strict text format only!)
    rec_json_warn = tmp_path / "rev_json_warn.json"
    rec_json_warn.write_text(
        json.dumps({"verdict": "PASS", "commit": fake_head, "warning": "Unresolved High finding: do not allocate"}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        L.verify_reviewer_pass_record(rec_json_warn)

    rec_json_plain = tmp_path / "rev_json_plain.json"
    rec_json_plain.write_text(json.dumps({"verdict": "PASS", "commit": fake_head}), encoding="utf-8")
    with pytest.raises(SystemExit):
        L.verify_reviewer_pass_record(rec_json_plain)


@pytest.mark.slow
def test_cumulative_cu_ledger_and_mocked_live_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Findings #2 & #4 regression: enforce cumulative ledger CU cap, exact colab_client API signatures,
    total wall-clock deadline, and full mocked allocation -> upload -> exec -> poll -> download -> stop lifecycle."""
    syn = _make_synthetic_o6_inputs(tmp_path / "syn_inputs")
    syn_cli = [
        "--ckpt", str(syn["ckpt"]),
        "--eval-pack", str(syn["eval_pack"]),
        "--priority-file", str(syn["priority"]),
        "--stages", str(syn["stages"]),
        "--inputs-manifest", str(syn["inputs_manifest"]),
    ]
    fake_head = "095bd25fb26062b90219e7df897747dc121f7c58"

    def fake_check_output(cmd, text=True):
        if "rev-parse" in cmd:
            return fake_head + "\n"
        return ""

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)

    rev_file = tmp_path / "rev_pass.txt"
    rev_file.write_text(f"Audited {fake_head}\nVERDICT: PASS\n", encoding="utf-8")

    # A. Cumulative ledger exceeding --cu-cap aborts BEFORE allocation
    out_over = tmp_path / "over_cap"
    out_over.mkdir()
    (out_over / "colab_cu_ledger.jsonl").write_text(
        json.dumps({"spent_cu": 6.5, "elapsed_s": 100.0, "allocated_gpu": "L4"}) + "\n",
        encoding="utf-8",
    )
    assert L.read_cumulative_ledger_cu(out_over / "colab_cu_ledger.jsonl") == pytest.approx(6.5)
    args_over = L.build_argparser().parse_args([
        *syn_cli,
        "--confirm-gpu-spend",
        "--reviewer-pass-record", str(rev_file),
        "--gpus", "L4,A100",
        "--cu-cap", "8.0",
        "--out-dir", str(out_over),
    ])
    with pytest.raises(SystemExit):
        L.run_live(args_over)

    # B. Full mocked live lifecycle verifying EVERY method's kwargs against real CC.ColabSession signatures!
    events: list[str] = []
    stops: list[list[str]] = []

    def _bind_check(method_name: str, args: tuple, kwargs: dict) -> None:
        sig = inspect.signature(getattr(CC.ColabSession, method_name))
        sig.bind(None, *args, **kwargs)

    class MockColabSession:
        def __init__(self, *args, **kwargs):
            _bind_check("__init__", args, kwargs)
            self.allocated_gpu = "L4"
            events.append("init")

        def __enter__(self):
            events.append("enter")
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            events.append("exit")

        def exec_python(self, *args, **kwargs):
            _bind_check("exec_python", args, kwargs)
            events.append("exec_python")
            return subprocess.CompletedProcess([], 0, "", "")

        def upload_file_chunked(self, *args, **kwargs):
            _bind_check("upload_file_chunked", args, kwargs)
            events.append("upload")
            return {"ok": True}

        def launch_detached(self, *args, **kwargs):
            _bind_check("launch_detached", args, kwargs)
            events.append("launch_detached")
            return "pid=1234"

        def poll_remote_job(self, *args, **kwargs):
            _bind_check("poll_remote_job", args, kwargs)
            events.append("poll_remote_job")
            return {"status": "done"}

        def download_file_chunked(self, remote_path, local_path, **kwargs):
            _bind_check("download_file_chunked", (remote_path, local_path), kwargs)
            Path(local_path).write_bytes(b"mock-artifact")
            events.append("download")
            return {"ok": True}

    out_live = tmp_path / "live_ok"
    out_json = tmp_path / "live_ok.json"
    args_live = L.build_argparser().parse_args([
        *syn_cli,
        "--confirm-gpu-spend",
        "--reviewer-pass-record", str(rev_file),
        "--gpus", "L4,A100",
        "--cu-cap", "8.0",
        "--out-dir", str(out_live),
        "--out-json", str(out_json),
    ])
    clock = [1000.0]

    def fake_mono() -> float:
        clock[0] += 5.0
        return clock[0]

    res = L.run_live(
        args_live,
        monotonic_fn=fake_mono,
        session_cls=MockColabSession,
        stop_runner=lambda cmd, **kw: stops.append(list(cmd)),
    )
    assert res["mode"] == "live"
    assert res["gpu"] == "L4"
    assert events[0:2] == ["init", "enter"]
    assert "upload" in events and "exec_python" in events and "launch_detached" in events
    assert "poll_remote_job" in events and "download" in events and events[-1] == "exit"
    assert len(stops) == 1 and "stop" in stops[0]

    # C. Slow upload exceeding total_wall_deadline_seconds aborts immediately & stops VM
    stops_up: list[list[str]] = []
    clock_up = [1000.0]

    class SlowUploadSession(MockColabSession):
        def upload_file_chunked(self, *args, **kwargs):
            super().upload_file_chunked(*args, **kwargs)
            clock_up[0] += 4000.0
            return {"ok": True}

    args_up = L.build_argparser().parse_args([
        *syn_cli,
        "--confirm-gpu-spend",
        "--reviewer-pass-record", str(rev_file),
        "--gpus", "L4,A100",
        "--cu-cap", "8.0",
        "--out-dir", str(tmp_path / "live_slow_up"),
    ])
    with pytest.raises(TimeoutError):
        L.run_live(
            args_up,
            monotonic_fn=lambda: clock_up[0],
            session_cls=SlowUploadSession,
            stop_runner=lambda cmd, **kw: stops_up.append(list(cmd)),
        )
    assert len(stops_up) == 1 and "stop" in stops_up[0]

    # D. Slow final download exceeding total_wall_deadline_seconds aborts (never returns success!) & stops VM
    stops_dl: list[list[str]] = []
    clock_dl = [1000.0]

    class SlowFinalDownloadSession(MockColabSession):
        def download_file_chunked(self, remote_path, local_path, **kwargs):
            super().download_file_chunked(remote_path, local_path, **kwargs)
            if str(remote_path).endswith("gen.log"):
                clock_dl[0] += 4000.0
            return {"ok": True}

    args_dl = L.build_argparser().parse_args([
        *syn_cli,
        "--confirm-gpu-spend",
        "--reviewer-pass-record", str(rev_file),
        "--gpus", "L4,A100",
        "--cu-cap", "8.0",
        "--out-dir", str(tmp_path / "live_slow_dl"),
    ])
    with pytest.raises(TimeoutError):
        L.run_live(
            args_dl,
            monotonic_fn=lambda: clock_dl[0],
            session_cls=SlowFinalDownloadSession,
            stop_runner=lambda cmd, **kw: stops_dl.append(list(cmd)),
        )
    assert len(stops_dl) == 1 and "stop" in stops_dl[0]

    # E. Real CC.ColabSession.__enter__ / __exit__ with deadline expiry MUST still run stop + usage + write CU ledger,
    #    even when post-stop `usage` or `sessions` raises TimeoutError!
    for mode, fail_cleanup_cmd in (
        ("slow_upload", None),
        ("slow_final_download", None),
        ("slow_upload", "usage"),
        ("slow_upload", "sessions"),
        ("slow_final_download", "usage"),
        ("slow_final_download", "sessions"),
    ):
        out_real = tmp_path / f"real_sess_{mode}_{fail_cleanup_cmd or 'ok'}"
        ledger_real = out_real / "colab_cu_ledger.jsonl"
        clock_real = [1000.0]
        seen_cmds: list[list[str]] = []

        def fake_real_run_cmd(cmd, *, timeout=300, check=True):
            seen_cmds.append(list(cmd))
            if "usage" in cmd:
                n_u = sum(1 for c in seen_cmds if "usage" in c)
                if n_u >= 2 and fail_cleanup_cmd == "usage":
                    raise TimeoutError("post-stop colab usage timed out")
                bal = 300.0 if n_u == 1 else 298.5
                return subprocess.CompletedProcess(
                    cmd, 0, f"Current balance: {bal:.2f} CU\nUsage rate: 2.73 CU/hr\nActive assignments: 0\n", ""
                )
            if "sessions" in cmd:
                n_s = sum(1 for c in seen_cmds if "sessions" in c)
                if n_s >= 2 and fail_cleanup_cmd == "sessions":
                    raise TimeoutError("post-stop colab sessions timed out")
                return subprocess.CompletedProcess(cmd, 0, "No active sessions.\n", "")
            if "start" in cmd or "connect" in cmd or "alloc" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "Connected L4\n", "")
            return subprocess.CompletedProcess(cmd, 0, "OK\n", "")

        def fake_real_exec_fn(session, code, config, **kw):
            return subprocess.CompletedProcess([], 0, "OK\n", "")

        # Monkeypatch upload/download/launch/poll on CC.ColabSession for this sub-test
        orig_up = CC.ColabSession.upload_file_chunked
        orig_dl = CC.ColabSession.download_file_chunked
        orig_ld = CC.ColabSession.launch_detached
        orig_pr = CC.ColabSession.poll_remote_job
        try:
            def _up(self, local_path, remote_path, **kw):
                if mode == "slow_upload":
                    clock_real[0] += 4000.0
                return "ok"

            def _dl(self, remote_path, local_path, **kw):
                Path(local_path).write_bytes(b"mock")
                if mode == "slow_final_download" and str(remote_path).endswith("gen.log"):
                    clock_real[0] += 4000.0
                return "ok"

            CC.ColabSession.upload_file_chunked = _up
            CC.ColabSession.download_file_chunked = _dl
            CC.ColabSession.launch_detached = lambda self, cmd, **kw: "pid=1"
            CC.ColabSession.poll_remote_job = lambda self, **kw: {"status": "done"}

            args_real = L.build_argparser().parse_args([
                *syn_cli,
                "--confirm-gpu-spend",
                "--reviewer-pass-record", str(rev_file),
                "--gpus", "L4,A100",
                "--cu-cap", "8.0",
                "--out-dir", str(out_real),
            ])
            with pytest.raises(TimeoutError):
                L.run_live(
                    args_real,
                    monotonic_fn=lambda: clock_real[0],
                    session_cls=CC.ColabSession,
                    stop_runner=lambda cmd, **kw: None,
                    base_run_cmd=fake_real_run_cmd,
                    base_exec_fn=fake_real_exec_fn,
                )
        finally:
            CC.ColabSession.upload_file_chunked = orig_up
            CC.ColabSession.download_file_chunked = orig_dl
            CC.ColabSession.launch_detached = orig_ld
            CC.ColabSession.poll_remote_job = orig_pr

        assert ledger_real.is_file(), f"CU ledger was not written after {mode} deadline expiry!"
        entries = [json.loads(ln) for ln in ledger_real.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(entries) == 1
        assert L.read_cumulative_ledger_cu(ledger_real) > 0.0
        assert any("stop" in c for c in seen_cmds)
        assert sum(1 for c in seen_cmds if "usage" in c) >= 2

    # F. Double-stop timeout (work succeeds, BOTH primary stop AND fallback stop time out):
    #    MUST still write conservative CU ledger AND raise RuntimeError (never silently return success!).
    out_dbl = tmp_path / "real_sess_double_stop_timeout"
    ledger_dbl = out_dbl / "colab_cu_ledger.jsonl"
    clock_dbl = [1000.0]

    def fake_dbl_run_cmd(cmd, *, timeout=300, check=True):
        if "stop" in cmd:
            raise subprocess.TimeoutExpired(cmd, timeout)
        if "usage" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, "Current balance: 300.00 CU\nUsage rate: 2.73 CU/hr\nActive assignments: 0\n", ""
            )
        if "sessions" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "No active sessions.\n", "")
        return subprocess.CompletedProcess(cmd, 0, "Connected L4\n", "")

    def fake_dbl_stop_runner(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout", 30))

    orig_up = CC.ColabSession.upload_file_chunked
    orig_dl = CC.ColabSession.download_file_chunked
    orig_ld = CC.ColabSession.launch_detached
    orig_pr = CC.ColabSession.poll_remote_job
    try:
        def _up_ok(self, local_path, remote_path, **kw):
            clock_dbl[0] += 5.0
            return "ok"

        def _dl_ok(self, remote_path, local_path, **kw):
            clock_dbl[0] += 5.0
            Path(local_path).write_bytes(b"mock")
            return "ok"

        CC.ColabSession.upload_file_chunked = _up_ok
        CC.ColabSession.download_file_chunked = _dl_ok
        CC.ColabSession.launch_detached = lambda self, cmd, **kw: "pid=1"
        CC.ColabSession.poll_remote_job = lambda self, **kw: {"status": "done"}

        args_dbl = L.build_argparser().parse_args([
            *syn_cli,
            "--confirm-gpu-spend",
            "--reviewer-pass-record", str(rev_file),
            "--gpus", "L4,A100",
            "--cu-cap", "8.0",
            "--out-dir", str(out_dbl),
        ])
        with pytest.raises(RuntimeError, match="shutdown unconfirmed"):
            L.run_live(
                args_dbl,
                monotonic_fn=lambda: clock_dbl[0],
                session_cls=CC.ColabSession,
                stop_runner=fake_dbl_stop_runner,
                base_run_cmd=fake_dbl_run_cmd,
                base_exec_fn=lambda session, code, config, **kw: subprocess.CompletedProcess([], 0, "OK\n", ""),
            )
    finally:
        CC.ColabSession.upload_file_chunked = orig_up
        CC.ColabSession.download_file_chunked = orig_dl
        CC.ColabSession.launch_detached = orig_ld
        CC.ColabSession.poll_remote_job = orig_pr

    assert ledger_dbl.is_file(), "CU ledger was not written after double-stop timeout!"
    dbl_entries = [json.loads(ln) for ln in ledger_dbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(dbl_entries) == 1
    assert L.read_cumulative_ledger_cu(ledger_dbl) > 0.0


@pytest.mark.slow
def test_launcher_safety_gates_and_tarball_smoke(tmp_path: Path) -> None:
    assert L.check_session("w16-o6-big1d-lift") == "w16-o6-big1d-lift"
    assert L.check_session("w16-o6-big1d-lift-r2") == "w16-o6-big1d-lift-r2"
    for bad in ("w16-w1a-glacier-search", "w16-big1d-dn3-div", "other-session"):
        with pytest.raises(SystemExit):
            L.check_session(bad)

    plans = L.plan_gpu_budgets(["L4", "A100"], cu_cap=8.0)
    assert plans["L4"]["fits_cu_cap"] is True
    assert plans["A100"]["fits_cu_cap"] is True

    args = L.build_argparser().parse_args(["--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        L.run_live(args)

    tar_info = L.build_and_smoke_test_code_tarball(tmp_path / "job_code.tar.gz")
    assert tar_info["import_smoke_pass"] is True
    assert tar_info["n_py_compiled"] >= 10


def test_preregistration_artifacts_valid() -> None:
    for fn in ("README.md", "summary.json", "model_health.json", "cpu_smoke.json", "colab_dryrun.json"):
        assert (RESULTS_DIR / fn).is_file(), f"Missing artifact: {fn}"

    summ = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    errs = SR.validate_summary(summ)
    assert errs == [], f"summary.json validation errors: {errs}"
    assert 0.0 <= summ["metrics"]["compute_units"] <= 8.0
    assert summ["metrics"]["casmi_files_read"] == 0
    assert summ["metrics"]["sealed_cluster_rows"] == 0

    mh = json.loads((RESULTS_DIR / "model_health.json").read_text(encoding="utf-8"))
    assert mh["pass"] is True
    assert mh["eval_pack_leak_audit"]["casmi_rows"] == 0
    assert mh["eval_pack_leak_audit"]["sealed_cluster_rows"] == 0
    assert mh["eval_pack_leak_audit"]["n_queries"] == 1175
    assert mh["eval_pack_leak_audit"]["held_out_overlap_molecule_id"] == 0

    dr = json.loads((RESULTS_DIR / "colab_dryrun.json").read_text(encoding="utf-8"))
    assert dr["pass"] is True
    assert dr["cu_spent"] == 0.0
    assert dr["casmi_files_read"] == 0
    assert dr["all_uploads_manifest_verified"] is True
    assert dr["code_tarball"]["import_smoke_pass"] is True

    sm = json.loads((RESULTS_DIR / "cpu_smoke.json").read_text(encoding="utf-8"))
    assert sm["n_queries_scored"] == 2
    assert sm["integrity"]["casmi_files_read"] == 0
    assert sm["integrity"]["sampled_sealed_clusters"] == 0
    assert sm["exclusions_applied"]["protected_keys_loaded"] == 579
    assert sm["exclusions_applied"]["excluded_queries_covered"] == 1175
    assert sm["exclusions_applied"]["all_nonsealed_queries_covered"] is True
    assert sm["seed_export"]["exported"] is True
    assert sm["seed_export"]["n_seeds"] > 0

    # Finding #2 regression: when the unversioned 4-way excluded_keys parquet is present in build/,
    # verify query 140's ABRPEISIHKWOPY from full index.arrow is excluded.
    if C.EXCLUDED_KEYS_DEFAULT.is_file():
        excl_map, excl_cov = C.load_excluded_keys()
        assert len(excl_cov) == 1175
        assert "ABRPEISIHKWOPY" in excl_map[140]
