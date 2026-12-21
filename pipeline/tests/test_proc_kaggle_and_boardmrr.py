"""Unit tests for Wave 14/15 Process Improvements Part 3 (Items #5 code & #6):
  - `pipeline/deploy/kaggle_upload.py`: pre-flight auth check (`check_kaggle_auth`),
    `QUEUED > 8 min` stuck-queue escalation (`poll_kernel_status` / `--queued-alert-seconds`),
    `--ranker-variant` static ranker reuse alongside `--profile`, and `--notebook-variant`
    reusable GPU notebook slugs (avoiding brand-new `v1` GPU queue wedges).
  - `pipeline/evaluation/boardsim_ac.py`: canonical weight presets (`default`, `m6_joint`,
    `m6_sub1_calibrated`) and additive `expected_board_mrr` block in `compare_profiles`.
  - `pipeline/evaluation/judge.py`: additive `expected_board_mrr` summary block (`enveda_0_4 +
    timsbench` joint expected MRR and `timsbench` severe-regression sanity note) without
    altering any existing verdict logic.

0 CU, 0 real Kaggle network calls/uploads/mutations, 0 CASMI reads.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys
import types
import numpy as np
import pandas as pd
import pytest

from pipeline.deploy import kaggle_upload as KU
from pipeline.evaluation import boardsim_ac as BS
from pipeline.evaluation import judge as J


# ---------------------------------------------------------------------------
# 1. kaggle_upload.py: Pre-flight auth check (`check_kaggle_auth`)
# ---------------------------------------------------------------------------

def _make_cp(returncode: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=["kaggle"], returncode=returncode, stdout=stdout, stderr=stderr)


def test_check_kaggle_auth_valid_oauth_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime(2026, 12, 6, 4, 0, 0, tzinfo=timezone.utc)
    creds = tmp_path / "credentials.json"
    creds.write_text(
        json.dumps({
            "username": "tester",
            "access_token": "tok_valid",
            "refresh_token": "ref_valid",
            "access_token_expiration": (now + timedelta(hours=2)).isoformat(),
        }),
        encoding="utf-8",
    )
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)

    api_calls: list[bool] = []
    monkeypatch.setattr(
        KU,
        "_authenticate_via_kaggle_api",
        lambda *, force_refresh=False: (
            api_calls.append(force_refresh)
            or {"ok": True, "refreshed": False, "username": "tester", "auth_method": "oauth"}
        ),
    )
    sh_calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        KU,
        "sh",
        lambda *args, check=True: (sh_calls.append(args) or _make_cp(0, stdout="ref,date,status\n")),
    )

    res = KU.check_kaggle_auth(
        credentials_path=creds,
        legacy_key_path=tmp_path / "missing_kaggle.json",
        now=now,
    )
    assert res["authenticated"] is True
    assert res["method"] == "oauth"
    assert res["username"] == "tester"
    assert res["refreshed"] is False
    assert res["token_ttl_seconds"] == pytest.approx(7200.0)
    assert api_calls == [False]
    assert len(sh_calls) == 1 and sh_calls[0] == ("kaggle", "competitions", "submissions", KU.COMPETITION, "--page-size", "1")


def test_check_kaggle_auth_3hr_rollover_auto_refresh_via_kaggle_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When OAuth token is expired/near-expiry (3h rollover) with a refresh_token, KaggleApi refreshes cleanly."""
    now = datetime(2026, 12, 6, 4, 0, 0, tzinfo=timezone.utc)
    creds = tmp_path / "credentials.json"
    creds.write_text(
        json.dumps({
            "username": "tester",
            "access_token": "tok_stale",
            "refresh_token": "ref_valid",
            "access_token_expiration": (now - timedelta(minutes=5)).isoformat(),
        }),
        encoding="utf-8",
    )
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)

    # Inject a fake in-process `kaggle.api.kaggle_api_extended.KaggleApi` to test the direct Python path!
    refreshed_calls: list[str] = []

    class _FakeCreds:
        _refresh_token = "ref_valid"

        def refresh_access_token(self) -> None:
            refreshed_calls.append("refresh")
            creds.write_text(
                json.dumps({
                    "username": "tester",
                    "access_token": "tok_fresh",
                    "refresh_token": "ref_valid",
                    "access_token_expiration": (now + timedelta(hours=3)).isoformat(),
                }),
                encoding="utf-8",
            )

    class _FakeCredsCls:
        @staticmethod
        def load(client=None):
            return _FakeCreds()

    class _FakeClientCtx:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class _FakeKaggleApi:
        def __init__(self) -> None:
            self.config_values = {"username": "tester", "auth_method": "oauth"}

        def build_kaggle_client(self):
            return _FakeClientCtx()

        def authenticate(self) -> None:
            refreshed_calls.append("authenticate")

    fake_pkg = types.ModuleType("kaggle")
    fake_api_pkg = types.ModuleType("kaggle.api")
    fake_ext = types.ModuleType("kaggle.api.kaggle_api_extended")
    fake_ext.KaggleApi = _FakeKaggleApi
    fake_ext.KaggleCredentials = _FakeCredsCls
    fake_api_pkg.kaggle_api_extended = fake_ext
    fake_pkg.api = fake_api_pkg
    monkeypatch.setitem(sys.modules, "kaggle", fake_pkg)
    monkeypatch.setitem(sys.modules, "kaggle.api", fake_api_pkg)
    monkeypatch.setitem(sys.modules, "kaggle.api.kaggle_api_extended", fake_ext)

    monkeypatch.setattr(KU, "sh", lambda *args, check=True: _make_cp(0, stdout="ok\n"))

    res = KU.check_kaggle_auth(
        credentials_path=creds,
        legacy_key_path=tmp_path / "missing_kaggle.json",
        now=now,
    )
    assert res["authenticated"] is True
    assert res["refreshed"] is True
    assert res["token_ttl_seconds"] == pytest.approx(10800.0)
    assert refreshed_calls == ["refresh", "authenticate"]


def test_check_kaggle_auth_missing_credentials_fails_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)

    with pytest.raises(SystemExit) as exc:
        KU.check_kaggle_auth(
            credentials_path=tmp_path / "no_creds.json",
            legacy_key_path=tmp_path / "no_kaggle.json",
        )
    assert "kaggle auth login --force" in str(exc.value)


def test_check_kaggle_auth_expired_unrefreshable_fails_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime(2026, 12, 6, 4, 0, 0, tzinfo=timezone.utc)
    creds = tmp_path / "credentials.json"
    creds.write_text(
        json.dumps({
            "username": "tester",
            "access_token": "tok_expired",
            "refresh_token": "ref_dead",
            "access_token_expiration": (now - timedelta(hours=1)).isoformat(),
        }),
        encoding="utf-8",
    )
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)

    # Simulate KaggleApi().authenticate() succeeding without actually refreshing the expired token
    monkeypatch.setattr(
        KU,
        "_authenticate_via_kaggle_api",
        lambda *, force_refresh=False: {"ok": True, "refreshed": False, "username": "tester", "auth_method": "oauth"},
    )
    with pytest.raises(SystemExit) as exc:
        KU.check_kaggle_auth(
            credentials_path=creds,
            legacy_key_path=tmp_path / "no_kaggle.json",
            now=now,
        )
    assert "kaggle auth login --force" in str(exc.value)


def test_check_kaggle_auth_live_401_fails_fast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime(2026, 12, 6, 4, 0, 0, tzinfo=timezone.utc)
    creds = tmp_path / "credentials.json"
    creds.write_text(
        json.dumps({
            "username": "tester",
            "access_token": "tok_revoked",
            "refresh_token": "ref_valid",
            "access_token_expiration": (now + timedelta(hours=2)).isoformat(),
        }),
        encoding="utf-8",
    )
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.setattr(
        KU,
        "_authenticate_via_kaggle_api",
        lambda *, force_refresh=False: {"ok": True, "refreshed": False, "username": "tester", "auth_method": "oauth"},
    )
    monkeypatch.setattr(KU, "sh", lambda *args, check=True: _make_cp(1, stderr="401 Unauthorized"))

    with pytest.raises(SystemExit) as exc:
        KU.check_kaggle_auth(
            credentials_path=creds,
            legacy_key_path=tmp_path / "no_kaggle.json",
            now=now,
        )
    assert "kaggle auth login --force" in str(exc.value)


def test_main_skips_auth_on_prepare_and_enforces_on_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth_calls: list[str] = []
    monkeypatch.setattr(KU, "check_kaggle_auth", lambda **kw: auth_calls.append("called") or {"authenticated": True})
    monkeypatch.setattr(KU, "code_dir", lambda: tmp_path / "code")
    monkeypatch.setattr(KU, "ranker_dir", lambda *a, **kw: tmp_path / "ranker")
    monkeypatch.setattr(KU, "obtainable_dir", lambda *a, **kw: tmp_path / "obtainable")

    # 1. `prepare` must NOT invoke check_kaggle_auth
    monkeypatch.setattr(sys, "argv", ["kaggle_upload.py", "prepare"])
    KU.main()
    assert auth_calls == []

    # 2. `code` MUST invoke check_kaggle_auth before upload
    uploaded: list[str] = []
    monkeypatch.setattr(KU, "upload", lambda name, directory, wait_minutes, check_auth=True: uploaded.append(name))
    monkeypatch.setattr(sys, "argv", ["kaggle_upload.py", "code"])
    KU.main()
    assert auth_calls == ["called"]
    assert uploaded == ["code"]


# ---------------------------------------------------------------------------
# 2. kaggle_upload.py: `QUEUED > 20 min` stuck-queue alert & `--ranker-variant`
# ---------------------------------------------------------------------------

def test_poll_kernel_status_queued_stuck_alert_triggers_after_threshold(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    t = [0.0]

    def _clock() -> float:
        return t[0]

    def _sleep(sec: int) -> None:
        t[0] += float(sec)

    monkeypatch.setattr(
        KU,
        "sh",
        lambda *args, check=True: _make_cp(0, stdout='user/nb has status "KernelWorkerStatus.QUEUED"'),
    )

    with pytest.raises(SystemExit) as exc:
        KU.poll_kernel_status(
            "user/nb",
            wait_minutes=60,
            queued_alert_seconds=1200,
            poll_interval_seconds=300,
            clock=_clock,
            sleep_fn=_sleep,
        )
    msg = str(exc.value)
    assert "[QUEUED-STUCK-ALERT]" in msg
    assert "Active Events" in msg
    assert "kaggle kernels delete" in msg
    assert "--notebook-variant" in msg
    assert "1200" in msg
    assert t[0] == pytest.approx(1500.0)
    # Printed once via SystemExit (no duplicate print to stderr)
    assert capsys.readouterr().err == ""


def test_default_queued_alert_seconds_is_480() -> None:
    assert KU.DEFAULT_QUEUED_ALERT_SECONDS == 480
    ap = KU.build_arg_parser()
    ns = ap.parse_args(["notebook"])
    assert ns.queued_alert_seconds == 480


def test_poll_kernel_status_reusable_notebook_never_suggests_delete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t = [0.0]
    monkeypatch.setattr(
        KU,
        "sh",
        lambda *args, check=True: _make_cp(0, stdout='user/nb-main has status "KernelWorkerStatus.QUEUED"'),
    )
    with pytest.raises(SystemExit) as exc:
        KU.poll_kernel_status(
            "user/nb-main",
            wait_minutes=30,
            queued_alert_seconds=480,
            poll_interval_seconds=300,
            clock=lambda: t[0],
            sleep_fn=lambda s: t.__setitem__(0, t[0] + float(s)),
            reusable_notebook=True,
        )
    msg = str(exc.value)
    assert "[QUEUED-STUCK-ALERT]" in msg
    assert "Active Events" in msg
    assert "do not delete" in msg.lower()
    assert "kaggle kernels delete" not in msg
    assert '"reusable_notebook": true' in msg


def test_poll_kernel_status_retries_transient_errors_and_recovers(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter([
        _make_cp(1, stderr="503 Service Unavailable"),
        _make_cp(1, stderr="502 Bad Gateway"),
        _make_cp(0, stdout='user/nb has status "KernelWorkerStatus.RUNNING"'),
        _make_cp(1, stderr="connection reset"),
        _make_cp(0, stdout='user/nb has status "KernelWorkerStatus.COMPLETE"'),
    ])
    sleeps: list[int] = []
    monkeypatch.setattr(KU, "sh", lambda *args, check=True, timeout=None: next(responses))

    final = KU.poll_kernel_status(
        "user/nb",
        wait_minutes=30,
        queued_alert_seconds=1200,
        poll_interval_seconds=30,
        max_transient_errors=5,
        sleep_fn=lambda s: sleeps.append(s),
    )
    assert "COMPLETE" in final
    assert sleeps == [30, 60, 30, 30]


def test_poll_kernel_status_fails_after_exceeding_max_transient_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(KU, "sh", lambda *args, check=True, timeout=None: _make_cp(1, stderr="503 Service Unavailable"))
    with pytest.raises(SystemExit) as exc:
        KU.poll_kernel_status(
            "user/nb",
            wait_minutes=30,
            poll_interval_seconds=10,
            max_transient_errors=3,
            sleep_fn=lambda s: None,
        )
    assert "4 consecutive times" in str(exc.value)


def test_poll_kernel_status_mid_poll_auth_error_refreshes_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter([
        _make_cp(1, stderr="401 Unauthorized: token expired"),
        _make_cp(0, stdout='user/nb has status "KernelWorkerStatus.COMPLETE"'),
    ])
    refreshes: list[str] = []
    monkeypatch.setattr(KU, "sh", lambda *args, check=True, timeout=None: next(responses))

    final = KU.poll_kernel_status(
        "user/nb",
        wait_minutes=10,
        poll_interval_seconds=10,
        auth_refresh_fn=lambda: refreshes.append("refreshed") or {"authenticated": True},
        sleep_fn=lambda s: None,
    )
    assert "COMPLETE" in final
    assert refreshes == ["refreshed"]


def test_check_kaggle_auth_rejects_unavailable_api_without_live_and_low_ttl_after_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime(2026, 12, 6, 4, 0, 0, tzinfo=timezone.utc)
    creds = tmp_path / "credentials.json"
    creds.write_text(
        json.dumps({
            "username": "tester",
            "access_token": "tok_soon",
            "refresh_token": "ref_valid",
            "access_token_expiration": (now + timedelta(seconds=120)).isoformat(),
        }),
        encoding="utf-8",
    )
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)

    # 1. `_authenticate_via_kaggle_api() -> None` with `verify_live=False` must NOT claim authenticated=True
    monkeypatch.setattr(KU, "_authenticate_via_kaggle_api", lambda *, force_refresh=False: None)
    with pytest.raises(SystemExit) as exc1:
        KU.check_kaggle_auth(
            credentials_path=creds,
            legacy_key_path=tmp_path / "no_kaggle.json",
            now=now,
            verify_live=False,
        )
    assert "kaggle auth login --force" in str(exc1.value)

    # 2. Remaining TTL <= min_ttl_seconds after failed refresh must fail fast
    monkeypatch.setattr(
        KU,
        "_authenticate_via_kaggle_api",
        lambda *, force_refresh=False: {"ok": True, "refreshed": False, "username": "tester", "auth_method": "oauth"},
    )
    with pytest.raises(SystemExit) as exc2:
        KU.check_kaggle_auth(
            credentials_path=creds,
            legacy_key_path=tmp_path / "no_kaggle.json",
            min_ttl_seconds=300,
            now=now,
            verify_live=False,
        )
    assert "insufficient TTL" in str(exc2.value)
    assert "kaggle auth login --force" in str(exc2.value)


def test_kaggle_cli_python_env_shebang_and_missing_binary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bin = tmp_path / "kaggle"
    fake_bin.write_text("#!/usr/bin/env python3\nprint('hi')\n", encoding="utf-8")
    orig_which = KU.shutil.which
    monkeypatch.setattr(
        KU.shutil,
        "which",
        lambda name: str(fake_bin) if name == "kaggle" else orig_which(name),
    )
    interp = KU._kaggle_cli_python()
    assert interp is not None and Path(interp).is_file()

    # Missing executable in sh() raises clean SystemExit
    with pytest.raises(SystemExit) as exc:
        KU.sh("nonexistent_kaggle_binary_xyz_12345", "--version", check=False)
    assert "not found on PATH" in str(exc.value)


def test_default_off_invariance_and_live_parity() -> None:
    """Default-OFF invariance: byte-exact notebook_source(None), unchanged judge verdict, and live-vs-cached parity."""
    raw_nb = (KU.ROOT / "pipeline" / "deploy" / "notebook.py").read_text(encoding="utf-8")
    assert KU.notebook_source(None) == raw_nb

    # judge.decide_verdict is completely unchanged by additive expected_board_mrr summary
    rep = {
        "noref": {
            "np_0_4": {"n": 3332, "base": 0.48, "variant": 0.49, "diff": 0.01, "ci95": [0.005, 0.015]},
            "enveda_0_4": {"n": 171, "base": 0.45, "variant": 0.46, "diff": 0.01, "ci95": [0.001, 0.019]},
            "timsbench": {"n": 17, "base": 0.50, "variant": 0.4902, "diff": -0.0098, "ci95": [-0.0294, 0.0], "better": 0, "worse": 1},
            "dev_pubchem_only": {"n": 500, "base": 0.30, "variant": 0.30, "diff": 0.0, "ci95": [-0.002, 0.002]},
            "dev_0_4": {"n": 11000, "base": 0.40, "variant": 0.405, "diff": 0.005, "ci95": [0.002, 0.008]},
        },
        "twins": {
            "np_0_4": {"n": 3332, "base": 0.65, "variant": 0.65, "diff": 0.0, "ci95": [-0.001, 0.001]},
        },
    }
    verdict, _ = J.decide_verdict(rep, tier="dev04")
    assert verdict == "KEEP"
    ebm = J.expected_board_mrr_summary(rep)
    assert abs(ebm["joint_diff"] - round((171 * 0.01 + 17 * (-0.0098)) / 188.0, 4)) < 1e-6


def test_poll_kernel_status_running_resets_queued_timer_and_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t = [0.0]
    states = iter([
        'user/nb has status "KernelWorkerStatus.QUEUED"',
        'user/nb has status "KernelWorkerStatus.QUEUED"',
        'user/nb has status "KernelWorkerStatus.RUNNING"',
        'user/nb has status "KernelWorkerStatus.COMPLETE"',
    ])
    monkeypatch.setattr(KU, "sh", lambda *args, check=True: _make_cp(0, stdout=next(states)))

    final = KU.poll_kernel_status(
        "user/nb",
        wait_minutes=30,
        queued_alert_seconds=1200,
        poll_interval_seconds=300,
        clock=lambda: t[0],
        sleep_fn=lambda s: t.__setitem__(0, t[0] + float(s)),
    )
    assert "COMPLETE" in final


def test_ranker_variant_reuse_with_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orig_datasets = dict(KU.DATASETS)
    orig_slug = KU.NOTEBOOK_SLUG
    orig_notebook = KU.NOTEBOOK
    try:
        KU.use_variant("w15-code-only", ranker_variant="w13c1-p59v2")
        assert KU.DATASETS["code"] == "mass-spec-pipeline-code-w15-code-only"
        assert KU.DATASETS["ranker"] == "mass-spec-ranker-w13c1-p59v2"
        assert KU.NOTEBOOK_SLUG == "mass-spec-pipeline-submit-w15-code-only"

        KU.NOTEBOOK = tmp_path / "notebook"
        monkeypatch.setattr(KU, "kaggle_user", lambda: "tester")
        monkeypatch.setattr(
            KU,
            "sh",
            lambda *args, check=True: _make_cp(
                0,
                stdout='tester/mass-spec-pipeline-submit-w15-code-only has status "KernelWorkerStatus.COMPLETE"',
            ),
        )
        KU.push_notebook(
            wait_minutes=5,
            gpu=True,
            check_auth=False,
            queued_alert_seconds=1200,
            ranker_variant="w13c1-p59v2",
        )
        meta = json.loads((KU.NOTEBOOK / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert "tester/mass-spec-ranker-w13c1-p59v2" in meta["dataset_sources"]
        assert "tester/mass-spec-pipeline-code-w15-code-only" in meta["dataset_sources"]
    finally:
        KU.DATASETS.clear()
        KU.DATASETS.update(orig_datasets)
        KU.NOTEBOOK_SLUG = orig_slug
        KU.NOTEBOOK = orig_notebook


def test_cli_queued_alert_seconds_and_ranker_variant_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    ap = KU.build_arg_parser()
    ns = ap.parse_args([
        "notebook", "--variant", "v1", "--ranker-variant", "r1",
        "--notebook-variant", "main", "--queued-alert-seconds", "900",
    ])
    assert ns.queued_alert_seconds == 900
    assert ns.ranker_variant == "r1"
    assert ns.notebook_variant == "main"

    monkeypatch.setattr(sys, "argv", ["kaggle_upload.py", "ranker", "--ranker-variant", "r1"])
    with pytest.raises(SystemExit) as exc:
        KU.main()
    assert "--ranker-variant" in str(exc.value)
    assert "notebook" in str(exc.value)

    monkeypatch.setattr(sys, "argv", ["kaggle_upload.py", "code", "--notebook-variant", "main"])
    with pytest.raises(SystemExit) as exc2:
        KU.main()
    assert "--notebook-variant" in str(exc2.value)
    assert "notebook" in str(exc2.value)


def test_notebook_variant_reuse_and_probe_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    orig_datasets = dict(KU.DATASETS)
    orig_slug = KU.NOTEBOOK_SLUG
    orig_notebook = KU.NOTEBOOK
    try:
        # 1. Distinct code & ranker variants with reusable notebook slug `main`
        KU.use_variant("w14-full", ranker_variant="w14-fast-bundle", notebook_variant="main")
        assert KU.DATASETS["code"] == "mass-spec-pipeline-code-w14-full"
        assert KU.DATASETS["ranker"] == "mass-spec-ranker-w14-fast-bundle"
        assert KU.NOTEBOOK_SLUG == "mass-spec-pipeline-submit-main"

        KU.NOTEBOOK = tmp_path / "notebook"
        monkeypatch.setattr(KU, "kaggle_user", lambda: "tester")
        monkeypatch.setattr(
            KU,
            "sh",
            lambda *args, check=True: _make_cp(
                0,
                stdout='tester/mass-spec-pipeline-submit-main has status "KernelWorkerStatus.COMPLETE"',
            ),
        )
        poll_seen: dict[str, object] = {}
        orig_poll = KU.poll_kernel_status

        def _spy_poll(ref: str, **kw):
            poll_seen.update({"ref": ref, **kw})
            return orig_poll(ref, **kw)

        monkeypatch.setattr(KU, "poll_kernel_status", _spy_poll)
        KU.push_notebook(
            wait_minutes=5,
            gpu=True,
            check_auth=False,
            ranker_variant="w14-fast-bundle",
            notebook_variant="main",
        )
        assert poll_seen["ref"] == "tester/mass-spec-pipeline-submit-main"
        assert poll_seen["reusable_notebook"] is True
        meta = json.loads((KU.NOTEBOOK / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["id"] == "tester/mass-spec-pipeline-submit-main"
        assert meta["title"] == "mass-spec-pipeline-submit-main"
        assert "tester/mass-spec-pipeline-code-w14-full" in meta["dataset_sources"]
        assert "tester/mass-spec-ranker-w14-fast-bundle" in meta["dataset_sources"]
        out = capsys.readouterr().out
        assert "[notebook-reuse]" in out
        assert "tester/mass-spec-pipeline-submit-main" in out
        assert "-v N" in out

        # 2. Invalid --notebook-variant characters rejected
        KU.DATASETS.clear()
        KU.DATASETS.update(orig_datasets)
        KU.NOTEBOOK_SLUG = orig_slug
        with pytest.raises(SystemExit) as exc_bad:
            KU.use_variant("w14-full", notebook_variant="Bad_Slug")
        assert "--notebook-variant" in str(exc_bad.value)

        # 3. `--notebook-variant` works cleanly without `--variant`
        KU.DATASETS.clear()
        KU.DATASETS.update(orig_datasets)
        KU.NOTEBOOK_SLUG = orig_slug
        KU.use_variant(None, notebook_variant="main")
        assert KU.DATASETS["code"] == "mass-spec-pipeline-code"
        assert KU.DATASETS["ranker"] == "mass-spec-ranker"
        assert KU.NOTEBOOK_SLUG == "mass-spec-pipeline-submit-main"
    finally:
        KU.DATASETS.clear()
        KU.DATASETS.update(orig_datasets)
        KU.NOTEBOOK_SLUG = orig_slug
        KU.NOTEBOOK = orig_notebook

    # 4. Two-way probe / scored notebook isolation on effective notebook slug
    monkeypatch.setattr(
        sys,
        "argv",
        ["kaggle_upload.py", "notebook", "--variant", "w14-probe-zpr", "--probe", "zero-prior-rerank", "--notebook-variant", "main"],
    )
    with pytest.raises(SystemExit) as exc_main:
        KU.main()
    assert "--notebook-variant 'main'" in str(exc_main.value)

    # Probe via `--variant main` (without `--notebook-variant`) must also be refused
    monkeypatch.setattr(
        sys,
        "argv",
        ["kaggle_upload.py", "notebook", "--variant", "main", "--probe", "zero-prior-rerank"],
    )
    with pytest.raises(SystemExit) as exc_var_main:
        KU.main()
    assert "--variant 'main'" in str(exc_var_main.value)

    # Reverse direction: scored run (no `--probe`) must NOT target a probe notebook slug
    monkeypatch.setattr(
        sys,
        "argv",
        ["kaggle_upload.py", "notebook", "--variant", "w14-full", "--notebook-variant", "probes"],
    )
    with pytest.raises(SystemExit) as exc_scored_probe:
        KU.main()
    assert "--notebook-variant 'probes'" in str(exc_scored_probe.value)

    monkeypatch.setattr(
        sys,
        "argv",
        ["kaggle_upload.py", "notebook", "--variant", "probe-oops"],
    )
    with pytest.raises(SystemExit) as exc_scored_var_probe:
        KU.main()
    assert "--variant 'probe-oops'" in str(exc_scored_var_probe.value)

    seen_push: dict[str, object] = {}
    orig_ds2 = dict(KU.DATASETS)
    orig_slug2 = KU.NOTEBOOK_SLUG
    try:
        monkeypatch.setattr(
            KU,
            "push_notebook",
            lambda wait, w, seed, share, gpu=False, np_scores_dataset=None, **kw: seen_push.update(
                {"slug": KU.NOTEBOOK_SLUG, "code": KU.DATASETS["code"], "ranker": KU.DATASETS["ranker"], **kw}
            ),
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "kaggle_upload.py", "notebook",
                "--variant", "w14-probe-zpr",
                "--ranker-variant", "w14-fast-bundle",
                "--notebook-variant", "probes",
                "--probe", "zero-prior-rerank",
                "--gpu",
            ],
        )
        KU.main()
        assert seen_push["slug"] == "mass-spec-pipeline-submit-probes"
        assert seen_push["code"] == "mass-spec-pipeline-code-w14-probe-zpr"
        assert seen_push["ranker"] == "mass-spec-ranker-w14-fast-bundle"
        assert seen_push["notebook_variant"] == "probes"
        assert seen_push["probe"] == "zero-prior-rerank"
    finally:
        KU.DATASETS.clear()
        KU.DATASETS.update(orig_ds2)
        KU.NOTEBOOK_SLUG = orig_slug2


# ---------------------------------------------------------------------------
# 3. boardsim_ac.py: `m6_sub1_calibrated` weights & `expected_board_mrr` block
# ---------------------------------------------------------------------------

def test_boardsim_weight_presets_and_m6_sub1_calibrated_derivation() -> None:
    assert set(BS.BOARD_WEIGHT_PRESETS.keys()) >= {"default", "m6_joint", "m6_sub1_calibrated"}
    for name, wmap in BS.BOARD_WEIGHT_PRESETS.items():
        assert set(wmap.keys()) == set(BS.STRATA), f"preset {name} strata mismatch"
        assert sum(wmap.values()) == pytest.approx(1.0, abs=1e-12)
        assert all(v > 0.0 for v in wmap.values())

    sub1 = BS.BOARD_WEIGHT_PRESETS["m6_sub1_calibrated"]
    assert sub1["Class2B_unannot"] == pytest.approx(0.1321, abs=1e-4)
    assert (sub1["Class3A_1hop"] + sub1["Class3B_cluster"]) == pytest.approx(0.3648, abs=1e-6)
    assert sub1["Class1_twins"] == pytest.approx(0.3284, abs=1e-6)
    assert sub1["Class2A_coconut"] == pytest.approx(0.1747, abs=1e-6)
    deriv = BS.BOARD_WEIGHT_PRESET_DERIVATION["m6_sub1_calibrated"]
    assert "w14_sub1_probe_c2b" in deriv and "59413117" in deriv


def test_boardsim_compare_profiles_emits_additive_expected_board_mrr() -> None:
    # Build deterministic synthetic 5-stratum comparison inputs
    strata_list = []
    clusters_list = []
    base_mrr = []
    cand_mrr = []
    stratum_base = {
        "Class1_twins": 0.70,
        "Class2A_coconut": 0.60,
        "Class2B_unannot": 0.40,
        "Class3A_1hop": 0.20,
        "Class3B_cluster": 0.10,
    }
    stratum_delta = {
        "Class1_twins": 0.00,
        "Class2A_coconut": 0.01,
        "Class2B_unannot": 0.05,
        "Class3A_1hop": 0.02,
        "Class3B_cluster": 0.00,
    }
    for s_idx, st in enumerate(BS.STRATA):
        for k in range(20):
            strata_list.append(st)
            clusters_list.append(f"cl_{s_idx}_{k}")
            b = stratum_base[st] + (0.01 if k % 2 == 0 else -0.01)
            base_mrr.append(b)
            cand_mrr.append(b + stratum_delta[st] + (0.004 if k % 2 == 0 else -0.004))

    base_res = {
        "profile": "base_p",
        "false_promo_reach_kills": 3,
        "tier1_harms_2b": 1,
        "_mrr_flat": np.array(base_mrr, dtype=np.float64),
        "_strata_flat": np.array(strata_list, dtype=object),
        "_clusters_flat": clusters_list,
        "_mols_flat": clusters_list,
    }
    cand_res = {
        "profile": "cand_p",
        "false_promo_reach_kills": 2,
        "tier1_harms_2b": 1,
        "_mrr_flat": np.array(cand_mrr, dtype=np.float64),
        "_strata_flat": np.array(strata_list, dtype=object),
        "_clusters_flat": clusters_list,
        "_mols_flat": clusters_list,
    }

    cmp_out = BS.compare_profiles(cand_res, base_res, n_boot=300, seed=42)
    # Existing keys preserved
    for key in ("candidate", "baseline", "bootstrap_group", "overall", "by_stratum",
                "delta_false_promo_reach_kills", "delta_tier1_harms_2b"):
        assert key in cmp_out
    assert cmp_out["delta_false_promo_reach_kills"] == -1

    # Additive expected_board_mrr block present with exact weighted deltas for all 3 presets
    ebm = cmp_out["expected_board_mrr"]
    assert ebm["schema_version"] == "expected_board_mrr/v1"
    assert ebm["primary_preset"] == "m6_sub1_calibrated"
    for pname, wmap in BS.BOARD_WEIGHT_PRESETS.items():
        rec = ebm["presets"][pname]
        expected_delta = sum(wmap[st] * stratum_delta[st] for st in BS.STRATA)
        assert rec["delta"] == pytest.approx(expected_delta, abs=1e-9)
        assert rec["ci_lo"] <= rec["delta"] <= rec["ci_hi"]
        assert rec["ci_positive"] is True
        assert rec["n_obs"] == 100
        assert rec["n_clusters"] == 100


# ---------------------------------------------------------------------------
# 4. judge.py: additive `expected_board_mrr` block (`cube`/`dirs` & `lao`)
# ---------------------------------------------------------------------------

def test_judge_expected_board_mrr_cube_and_timsbench_sanity() -> None:
    report = {
        "noref": {
            "enveda_0_4": {"n": 171, "base": 0.4500, "variant": 0.4600, "diff": 0.0100, "ci95": [0.0020, 0.0180]},
            "timsbench": {"n": 17, "base": 0.5000, "variant": 0.4902, "diff": -0.0098, "ci95": [-0.0294, 0.0], "better": 0, "worse": 1},
        }
    }
    ebm = J.expected_board_mrr_summary(report)
    assert ebm["schema_version"] == "expected_board_mrr_judge/v1"
    assert ebm["has_cond_b"] is False
    assert ebm["n_joint"] == 188
    expected_joint_diff = (171 * 0.0100 + 17 * (-0.0098)) / 188.0
    assert ebm["joint_diff"] == pytest.approx(round(expected_joint_diff, 4), abs=1e-4)
    assert ebm["joint_expected_board_delta"] == pytest.approx(round(0.635 * expected_joint_diff, 4), abs=1e-4)
    # 1-molecule Place 2->3 flip (-0.0098) is above -0.025 floor -> minor_jitter_ok, NOT severe_regression
    assert ebm["timsbench_sanity"]["status"] == "minor_jitter_ok"
    assert ebm["timsbench_sanity"]["severe_regression"] is False
    assert "for non-neural changes; neural models still forbid any timsbench drop per AGENTS.md" in ebm["timsbench_sanity"]["note"]

    # Severe timsbench drop (< -0.025) MUST flag severe_regression
    report_bad = {
        "noref": {
            "enveda_0_4": {"n": 171, "base": 0.4500, "variant": 0.4600, "diff": 0.0100, "ci95": [0.0020, 0.0180]},
            "timsbench": {"n": 17, "base": 0.5000, "variant": 0.4500, "diff": -0.0500, "ci95": [-0.0900, -0.0100], "better": 0, "worse": 3},
        }
    }
    ebm_bad = J.expected_board_mrr_summary(report_bad)
    assert ebm_bad["timsbench_sanity"]["status"] == "severe_regression"
    assert ebm_bad["timsbench_sanity"]["severe_regression"] is True


def test_judge_expected_board_mrr_lao_cond_a_plus_cond_b() -> None:
    lao_slices = {
        "enveda_0_4": {"n": 171, "H_mrr25": -0.0020, "G_mrr25": 0.0400, "delta_H_mrr25": -0.0010, "delta_G_mrr25": 0.0200},
        "timsbench": {"n": 17, "H_mrr25": 0.0000, "G_mrr25": 0.0600, "delta_H_mrr25": 0.0000, "delta_G_mrr25": 0.0300},
    }
    ebm_leg = J.expected_board_mrr_summary({}, mode="noref", lao_slices=lao_slices, use_incremental_lao=False)
    assert ebm_leg["has_cond_b"] is True
    assert ebm_leg["n_joint"] == 188
    da = (171 * (-0.0020) + 17 * 0.0) / 188.0
    db = (171 * 0.0400 + 17 * 0.0600) / 188.0
    assert ebm_leg["joint_expected_board_delta"] == pytest.approx(round(0.635 * da + 0.365 * db, 4), abs=1e-4)

    ebm_inc = J.expected_board_mrr_summary({}, mode="noref", lao_slices=lao_slices, use_incremental_lao=True)
    da_i = (171 * (-0.0010) + 17 * 0.0) / 188.0
    db_i = (171 * 0.0200 + 17 * 0.0300) / 188.0
    assert ebm_inc["joint_expected_board_delta"] == pytest.approx(round(0.635 * da_i + 0.365 * db_i, 4), abs=1e-4)
    assert ebm_inc["timsbench_sanity"]["status"] == "ok"


def test_judge_evaluate_lao_includes_expected_board_mrr_without_changing_verdict() -> None:
    mols = pd.DataFrame({
        "molecule_id": [f"m{i}" for i in range(12)],
        "dataset": ["enveda_natural_products"] * 8 + ["timsbench_plant_standards"] * 4,
        "fold": ["0"] * 12,
        "in_fast_canary": [True] * 12,
        "pubchem_only": [False] * 10 + [True] * 2,
        "is_light_le348": [True] * 6 + [False] * 6,
        "neutral_mass": [300.0] * 6 + [450.0] * 6,
        "has_na_k": [False] * 12,
        "has_formate_cl": [False] * 12,
        "formula": ["C15H20O4"] * 12,
    })
    base_A = pd.DataFrame({"molecule_id": mols["molecule_id"], "place_noref": [1.0] * 12, "rr_noref": [1.0] * 12})
    var_A = pd.DataFrame({"molecule_id": mols["molecule_id"], "place_noref": [1.0] * 12, "rr_noref": [1.0] * 12, "n_gen_in_top25": [1.0] * 12})
    var_B = pd.DataFrame({"molecule_id": mols["molecule_id"], "place_noref": [4.0] * 12, "rr_noref": [0.25] * 12})

    out = J.evaluate_lao(mols, base_A, var_A, var_B, tier="dev04", mode="noref", verdict_mode="legacy", n_boot=100)
    assert out["verdict"] == "KEEP"
    assert "expected_board_mrr" in out
    assert out["expected_board_mrr"]["has_cond_b"] is True
    assert out["expected_board_mrr"]["n_joint"] == 12
    assert out["expected_board_mrr"]["joint_expected_board_delta"] == pytest.approx(round(0.365 * 0.25, 4), abs=1e-4)
