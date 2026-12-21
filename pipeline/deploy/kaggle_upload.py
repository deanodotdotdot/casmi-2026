"""Upload what a Kaggle submission needs: five private datasets and the notebook that reads them (the competition is
notebook-only and offline).

  .venv/bin/python -I pipeline/deploy/kaggle_upload.py index      # the isomer index: build/formula_to_isomer/index/
  .venv/bin/python -I pipeline/deploy/kaggle_upload.py reference  # the reference spectra: build/isomer_rank/reference/
  .venv/bin/python -I pipeline/deploy/kaggle_upload.py ranker     # the ranker's checkpoint, GLACIER's and the RDKit wheels, build/kaggle/ranker/
  .venv/bin/python -I pipeline/deploy/kaggle_upload.py code       # the pipeline's code: pipeline/ and clean/ as code.zip
  .venv/bin/python -I pipeline/deploy/kaggle_upload.py analogue   # the analogue term: the library molecules' fingerprints, build/kaggle/analogue/
  .venv/bin/python -I pipeline/deploy/kaggle_upload.py obtainable [--obtainable FILE]   # npobt's table of keys, build/kaggle/obtainable/
  .venv/bin/python -I pipeline/deploy/kaggle_upload.py notebook [--weights NAME] [--share Q | --share annotated-first] [--gpu]   # push pipeline/deploy/notebook.py and run it on the public test file
  .venv/bin/python -I pipeline/deploy/kaggle_upload.py prepare    # build/kaggle/code/ and build/kaggle/ranker/ only (and build/kaggle/obtainable/
                                                                  # for a --weights set with npobt): nothing is uploaded
  ... code|ranker|notebook --variant NAME   # the code, ranker and notebook under names of their own (below)

`index`, `reference`, `ranker`, `code`, `analogue`, `embedding` and `obtainable` create the dataset, or add a version when it exists, and wait until Kaggle has processed it.
`--variant NAME` gives the code dataset, the ranker dataset and the notebook names of their own (`<name>-NAME`), so that
two lines of work submitting at the same time cannot overwrite each other's code or cut off each other's run (on 13
November 2026 a push of the fragment and analogue set cut off the GLACIER run that way); the index, the reference spectra and the analogue
structures, the embeddings file and npobt's table stay shared. Passing `--notebook-variant NAME` overrides only the
notebook slug to point at a shared reusable notebook (e.g. `main` or `probes`), which removes that per-run notebook
isolation: never push to the same reusable notebook while another version of it is still `RUNNING` or `QUEUED`.
`notebook` pushes a new version of the private notebook, waits for its run (with a `QUEUED > 8 min` stuck-queue alert
via `--queued-alert-seconds`) and downloads its output (submission.csv, the stages' records, the log) to
build/kaggle/notebook/output/. None of them submits to the competition: that is `kaggle competitions submit -v N` on a
notebook version, the user's call. Every network command (`code`, `ranker`, `notebook`, `index`, `reference`,
`analogue`, `embedding`, `obtainable`) runs a mandatory pre-flight auth check (`check_kaggle_auth`, skipped for local
`prepare`) that validates/refreshes OAuth via `KaggleApi().authenticate()` and fails fast with `kaggle auth login --force`
if expired or missing.

Fast path for code/profile-only changes (0 GB model re-upload) and reusable notebook slugs (avoids brand-new v1 GPU queue wedges):
  1. `.venv/bin/python -I pipeline/deploy/kaggle_upload.py code --variant <V>`
  2. `.venv/bin/python -I pipeline/deploy/kaggle_upload.py notebook --variant <V> --ranker-variant <EXISTING_RANKER_V> --notebook-variant main --profile <PROFILE> --gpu`
     (for diagnostic probes, use `--notebook-variant probes`; pass `-v N` explicitly when submitting, and never push while a version of that notebook is running)
To ship another dataset, add an entry to DATASETS and a function that returns its directory.

  index  <user>/mass-spec-isomer-index: index.arrow, formula_keys.npy, formula_starts.npy, record.json. The directory
         is uploaded from where it is; its parts/ subdirectory (--dir-mode skip) and its build logs are left out.
  reference  <user>/mass-spec-reference-spectra: the reference spectra filed by competition key and adduct
         (pipeline/isomer_rank/reference.py): keys.npy, group_codes.npy, group_starts.npy, spectrum_*.npy, peak_mz.npy,
         peak_intensity.npy, record.json (1.8 GB). Uploaded from where it is.
  code   <user>/mass-spec-pipeline-code: code.zip (the .py files of pipeline/ and clean/, without tests, results and
         deploy, and the fitted sets of weights, pipeline/isomer_rank/weight_sets/*.json) and code.json
         (the git commit and the files), written to build/kaggle/code/.
  ranker <user>/mass-spec-ranker: the files of the sets with the ranker, assembled in build/kaggle/ranker/ as copies (no
         links): the checkpoint the shipped `ranker` set names (its ranker_file; final30.pt when it names none; from
         build/isomer_rank/ranker/, copied there by `pipeline/isomer_rank/contrastive.py install`), its record as
         ranker_record.json, GLACIER's release checkpoint glacier_msg.ckpt when a shipped set holds GLACIER's term
         (ranker-glacier; from build/glacier/, copied there by `pipeline/glacier/bulk.py install`, its SHA-256 checked),
         the RDKit wheels (rdkit RDKIT_VERSION for CPython 3.11, 3.12 and 3.13, manylinux_2_28_x86_64,
         downloaded once from PyPI into build/kaggle/wheels/ with `uvx --from pip pip download`, as the archive's
         deployment did) and ranker_manifest.json (each file's SHA-256, the git commit). Kaggle's image has torch but no
         RDKit; the notebook installs the wheel of its Python with pip, offline, and the ranking stage uses RDKit for
         its scorers alone (the fingerprints, GLACIER, the fragments and analogues).
  analogue <user>/mass-spec-analogue-structures: the analogue term's table of the library molecules' fingerprints, keyed by the
         reference file's competition keys (pipeline/isomer_rank/analogue.py build_structures: structures.parquet, 22.5
         MB, and its record structures.json), copied from build/isomer_rank/analogue/ to build/kaggle/analogue/.
  obtainable <user>/mass-spec-coconut-obtainable: npobt's table of keys (pipeline/isomer_rank/annotation_kind.py; built by
         pipeline/results/isomer_rank/scripts/coconut_fields.py obtainable-table): coconut_obtainable.parquet, 1 MB,
         and obtainable_manifest.json (its SHA-256, the git commit), copied to build/kaggle/obtainable/ from --obtainable
         (default: the built inputs' isomer_rank/coconut_obtainable.parquet, else this checkout's, as the stage looks).
  notebook  <user>/mass-spec-pipeline-submit: one cell, pipeline/deploy/notebook.py with its WEIGHTS set by --weights (and its
         SHARE by --share: the ranking stage's PubChem-only class share, a number strictly between 0 and 1, or
         "annotated-first", its limit at 0; off by default)
         (default: the stage's shipped default set, pipeline/isomer_rank/weights.py's DEFAULT; a shipped set's name, or
         shipped sets combined by name, joined by "+", as `ranker-glacier+ranker-fragments-analogues`); the competition
         and the datasets attached (the ranker's, which holds GLACIER's checkpoint too, for a set with the ranker; the
         analogue structures' for a set with the analogue term: ranker-fragments-analogues,
         ranker-glacier-fragments-analogues, or a combined name with one of them; the embeddings file's for a set with
         e; npobt's table's for a set with npobt), internet off, no GPU by default (`--gpu` enables Kaggle's GPU
         accelerator, e.g., T4x2, in kernel-metadata.json; `--np-scores-dataset` attaches an optional precomputed
         NP_Score sidecar dataset, or `--np-scores FILE` on `ranker`/`prepare` bundles `np_scores.parquet` beside the
         checkpoints).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`
import pipeline.config as CFG  # noqa: E402 (standard library + paths only: single source of truth for options & profiles)
from pipeline.paths import INPUTS, OUT  # noqa: E402 (standard library only: the shared inputs, this checkout's outputs)

INDEX = INPUTS / "formula_to_isomer" / "index"
REFERENCE = INPUTS / "isomer_rank" / "reference"
RANKER = INPUTS / "isomer_rank" / "ranker"
GLACIER = INPUTS / "glacier" / "glacier_msg.ckpt"  # pipeline.glacier.CHECKPOINT, named here so that this script imports no more of the pipeline than paths.py
CODE = OUT / "kaggle" / "code"
RANKER_DATASET = OUT / "kaggle" / "ranker"
WHEELS = INPUTS / "kaggle" / "wheels"
NOTEBOOK = OUT / "kaggle" / "notebook"
ANALOGUE = INPUTS / "isomer_rank" / "analogue"
ANALOGUE_DATASET = OUT / "kaggle" / "analogue"
EMBEDDING = INPUTS / "isomer_rank" / "embedding_library"  # pipeline/isomer_rank/embedding_term.py LIBRARY_DIR (scripts/reference_embeddings.py library writes it)
EMBEDDING_DATASET = OUT / "kaggle" / "embedding"
EMBEDDING_FILES = ("embeddings.npy", "keys.npy", "observation_key.npy", "record.json")
OBTAINABLE_TABLE = "isomer_rank/coconut_obtainable.parquet"  # pipeline/isomer_rank/annotation_kind.py TABLE, under the built inputs
OBTAINABLE_DATASET = OUT / "kaggle" / "obtainable"
WEIGHT_SETS = ROOT / "pipeline" / "isomer_rank" / "weight_sets"  # the shipped sets of weights, one JSON file each (pipeline/isomer_rank/weights.py reads them)
PROFILES = ROOT / "pipeline" / "profiles"  # declarative JSON profiles (pipeline/config.py reads them)
DATASETS = {"index": "mass-spec-isomer-index", "reference": "mass-spec-reference-spectra", "code": "mass-spec-pipeline-code", "ranker": "mass-spec-ranker",
            "analogue": "mass-spec-analogue-structures", "embedding": "mass-spec-embedding-library", "obtainable": "mass-spec-coconut-obtainable"}
RDKIT_VERSION = "2026.3.3"  # the version the isomer index was built and checked with (rdBase 2026.03.3)
RDKIT_PYTHONS = ("3.11", "3.12", "3.13")  # Kaggle's Python is 3.13 today; one wheel each, as the archive shipped
FINAL30 = "final30.pt"


def checkpoint_name() -> str:
    """The checkpoint the shipped `ranker` set was fitted with (its file in weight_sets/, `ranker_file`; final30.pt when
    it names none)."""
    return json.loads((WEIGHT_SETS / "ranker.json").read_text()).get("ranker_file") or FINAL30


def record_name(name: str) -> str:
    """The install record of a checkpoint in build/isomer_rank/ranker/ (pipeline/isomer_rank/contrastive.py, record_file)."""
    return "record.json" if name == FINAL30 else f"{Path(name).stem}.record.json"
NOTEBOOK_SLUG = "mass-spec-pipeline-submit"
# pipeline/submission.py PROBES (this script imports no numpy); a test keeps them equal
PROBES = (
    "first-only",
    "tail-shuffle",
    "window-26-50",
    "window-51-75",
    "window-76-100",
    "bottom-40-spectral",
    "heavy-half",
    "generated-at-place",
    "generated-only",
    "unannotated-db-at-place",
    "non-promoted-at-place",
    "c3-generated-pool-only",
    "zero-prior-rerank",
    "preshortlist-rescues-only",
)
NO_SEED_PROBES = (
    "first-only",
    "bottom-40-spectral",
    "heavy-half",
    "generated-at-place",
    "generated-only",
    "unannotated-db-at-place",
    "non-promoted-at-place",
    "c3-generated-pool-only",
    "zero-prior-rerank",
    "preshortlist-rescues-only",
)
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
DEFAULT_CREDENTIALS_PATH = Path.home() / ".kaggle" / "credentials.json"
DEFAULT_LEGACY_KEY_PATH = Path.home() / ".kaggle" / "kaggle.json"
DEFAULT_MIN_TOKEN_TTL_SECONDS = 300
DEFAULT_QUEUED_ALERT_SECONDS = 480  # 8 minutes continuous QUEUED -> stuck-queue escalation
DEFAULT_POLL_INTERVAL_SECONDS = 30
_AUTH_ERROR_RE = re.compile(r"401|unauthorized|unauthenticated|invalid credentials|expired|token|not logged in|authenticate", re.IGNORECASE)


def apply_staging_dir(staging_dir: str | Path) -> Path:
    """Redirect `CODE`, `RANKER_DATASET`, `NOTEBOOK`, and `OBTAINABLE_DATASET` under `staging_dir`."""
    global CODE, RANKER_DATASET, NOTEBOOK, OBTAINABLE_DATASET
    stg = Path(staging_dir).resolve()
    CODE = stg / "code"
    RANKER_DATASET = stg / "ranker"
    NOTEBOOK = stg / "notebook"
    OBTAINABLE_DATASET = stg / "obtainable"
    return stg


def use_variant(
    variant: str | None,
    ranker_variant: str | None = None,
    notebook_variant: str | None = None,
) -> None:
    """The code and ranker datasets and the notebook under names of their own: `<name>-<variant>`.
    `ranker_variant` names the ranker dataset alone (`mass-spec-ranker-<ranker_variant>`), so that a notebook and its
    code under one variant read the ranker dataset another variant uploaded (0 GB model re-upload).
    `notebook_variant` names the notebook slug alone (`mass-spec-pipeline-submit-<notebook_variant>`), so each run can
    keep distinct `code`/`ranker` dataset variants while reusing an initialized GPU notebook slug (`v2+`, e.g. `main`
    or `probes`) instead of creating a brand-new `v1` GPU notebook on every run."""
    global NOTEBOOK_SLUG
    for v, flag in (
        (variant, "--variant"),
        (ranker_variant, "--ranker-variant"),
        (notebook_variant, "--notebook-variant"),
    ):
        if v and not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", v):
            sys.exit(f"{flag} {v!r}: lower-case letters, digits and single hyphens")
    base_ranker = DATASETS["ranker"]
    base_slug = NOTEBOOK_SLUG
    if variant:
        for name in ("code", "ranker"):
            DATASETS[name] = f"{DATASETS[name]}-{variant}"
        NOTEBOOK_SLUG = f"{base_slug}-{variant}"
    if ranker_variant:
        DATASETS["ranker"] = f"{base_ranker}-{ranker_variant}"
    if notebook_variant:
        NOTEBOOK_SLUG = f"{base_slug}-{notebook_variant}"


def sh(*args: str, check: bool = True, timeout: float | None = None) -> subprocess.CompletedProcess:
    print("$ " + " ".join(args), flush=True)
    try:
        return subprocess.run(args, check=check, text=True, capture_output=True, timeout=timeout)
    except FileNotFoundError as exc:
        cmd_name = args[0] if args else "command"
        sys.exit(f"required executable {cmd_name!r} not found on PATH ({exc}); install Kaggle CLI and run `kaggle auth login --force`")
    except subprocess.TimeoutExpired as exc:
        sys.exit(f"command timed out after {timeout}s: {' '.join(args)} ({exc})")


_DEFAULT_SH = sh


def _sh_call(*args: str, check: bool = True, timeout: float | None = None) -> subprocess.CompletedProcess:
    """Invoke `sh`, passing `timeout` only when `sh` is the unstubbed default or accepts `timeout`."""
    if timeout is None or sh is _DEFAULT_SH:
        return sh(*args, check=check, **({} if timeout is None else {"timeout": timeout}))
    try:
        return sh(*args, check=check, timeout=timeout)
    except TypeError:
        return sh(*args, check=check)


def kaggle_user() -> str:
    m = re.search(r"username:\s*(\S+)", sh("kaggle", "config", "view").stdout)
    if not m:
        sys.exit("no Kaggle username: run `kaggle auth login --force`")
    return m.group(1)


def _resolve_kaggle_config_paths(
    credentials_path: Path | str | None = None,
    legacy_key_path: Path | str | None = None,
) -> tuple[Path, Path]:
    cfg_dir = Path(os.environ["KAGGLE_CONFIG_DIR"]).expanduser() if os.environ.get("KAGGLE_CONFIG_DIR") else Path.home() / ".kaggle"
    creds = Path(credentials_path).expanduser() if credentials_path is not None else (cfg_dir / "credentials.json")
    legacy = Path(legacy_key_path).expanduser() if legacy_key_path is not None else (cfg_dir / "kaggle.json")
    return creds, legacy


def _read_oauth_credentials(creds_path: Path, now: datetime | None = None) -> dict[str, Any] | None:
    """Parse ~/.kaggle/credentials.json and compute remaining access-token TTL in seconds."""
    if not creds_path.is_file():
        return None
    try:
        data = json.loads(creds_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"corrupt": True, "path": str(creds_path)}
    if not isinstance(data, dict):
        return {"corrupt": True, "path": str(creds_path)}
    now_utc = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    exp_raw = data.get("access_token_expiration") or ""
    ttl_seconds: float | None = None
    if exp_raw:
        try:
            exp_dt = datetime.fromisoformat(str(exp_raw))
            if exp_dt.tzinfo is None:
                exp_dt = exp_dt.replace(tzinfo=timezone.utc)
            ttl_seconds = (exp_dt.astimezone(timezone.utc) - now_utc).total_seconds()
        except ValueError:
            ttl_seconds = -1.0
    return {
        "corrupt": False,
        "path": str(creds_path),
        "username": str(data.get("username") or ""),
        "has_access_token": bool(data.get("access_token")),
        "has_refresh_token": bool(data.get("refresh_token")),
        "access_token_expiration": str(exp_raw),
        "ttl_seconds": ttl_seconds,
    }


def _kaggle_cli_python() -> str | None:
    """Return the Python interpreter from the `kaggle` CLI shebang if it exists (handles uv-tool and `/usr/bin/env`)."""
    exe = shutil.which("kaggle")
    if not exe:
        return None
    try:
        first_line = Path(exe).read_text(encoding="utf-8", errors="ignore").splitlines()[0].strip()
    except (OSError, IndexError):
        return None
    if not first_line.startswith("#!"):
        return None
    parts = first_line[2:].strip().split()
    if not parts:
        return None
    if Path(parts[0]).name == "env":
        # Handle `#!/usr/bin/env python3` or `#!/usr/bin/env -S python3 ...`
        idx = 1
        while idx < len(parts) and parts[idx].startswith("-"):
            idx += 1
        if idx >= len(parts):
            return None
        resolved = shutil.which(parts[idx])
        return resolved if (resolved and Path(resolved).is_file()) else None
    interp = parts[0]
    if interp and Path(interp).is_file():
        return interp
    return None


def _authenticate_via_kaggle_api(*, force_refresh: bool = False) -> dict[str, Any] | None:
    """Try refreshing/validating OAuth via Kaggle's Python `KaggleApi().authenticate()`.

    Handles both in-process `kaggle` package imports and uv-tool isolated `kaggle` CLI Python installs.
    When `force_refresh=True` (to work around Kaggle CLI 2.2.5's 3-hour rollover / `-timedelta(minutes=30)`
    expiry-check bug), refreshes the OAuth access token via `KaggleCredentials.refresh_access_token()` when
    a `refresh_token` is stored.
    """
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi  # type: ignore[import-not-found]
    except ImportError:
        KaggleApi = None

    if KaggleApi is not None:
        api = KaggleApi()
        refreshed = False
        if force_refresh:
            try:
                from kaggle.api import kaggle_api_extended as kae  # type: ignore[import-not-found]

                creds_cls = getattr(kae, "KaggleCredentials", None)
                if creds_cls is not None and hasattr(api, "build_kaggle_client"):
                    with api.build_kaggle_client() as client:
                        creds = creds_cls.load(client=client)
                        if creds is not None and getattr(creds, "_refresh_token", None):
                            creds.refresh_access_token()
                            refreshed = True
            except Exception:
                # Fall through to standard api.authenticate(); caller will re-check TTL and fail fast if dead.
                pass
        api.authenticate()
        cfg = getattr(api, "config_values", {}) or {}
        return {
            "ok": True,
            "refreshed": refreshed,
            "username": str(cfg.get("username") or ""),
            "auth_method": str(cfg.get("auth_method") or "kaggle_api"),
        }

    py = _kaggle_cli_python()
    if not py:
        return None
    snippet = (
        "import json, sys\n"
        "from kaggle.api.kaggle_api_extended import KaggleApi\n"
        "force_refresh = sys.argv[1] == '1'\n"
        "api = KaggleApi()\n"
        "refreshed = False\n"
        "if force_refresh:\n"
        "    try:\n"
        "        from kaggle.api import kaggle_api_extended as kae\n"
        "        creds_cls = getattr(kae, 'KaggleCredentials', None)\n"
        "        if creds_cls is not None and hasattr(api, 'build_kaggle_client'):\n"
        "            with api.build_kaggle_client() as client:\n"
        "                creds = creds_cls.load(client=client)\n"
        "                if creds is not None and getattr(creds, '_refresh_token', None):\n"
        "                    creds.refresh_access_token()\n"
        "                    refreshed = True\n"
        "    except Exception:\n"
        "        pass\n"
        "api.authenticate()\n"
        "cfg = getattr(api, 'config_values', {}) or {}\n"
        "print(json.dumps({'ok': True, 'refreshed': refreshed, 'username': str(cfg.get('username') or ''), 'auth_method': str(cfg.get('auth_method') or 'kaggle_api')}))\n"
    )
    try:
        r = subprocess.run(
            [py, "-c", snippet, "1" if force_refresh else "0"],
            check=False,
            text=True,
            capture_output=True,
            timeout=30,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"Kaggle CLI Python interpreter not found ({py}): {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"KaggleApi().authenticate() timed out after 30s: {exc}") from exc
    if r.returncode != 0:
        detail = (r.stdout + r.stderr).strip() or f"exit code {r.returncode}"
        raise RuntimeError(f"KaggleApi().authenticate() failed: {detail}")
    lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    if not lines:
        return {"ok": True, "refreshed": False, "username": "", "auth_method": "kaggle_api"}
    return json.loads(lines[-1])


def check_kaggle_auth(
    *,
    credentials_path: Path | str | None = None,
    legacy_key_path: Path | str | None = None,
    min_ttl_seconds: int = DEFAULT_MIN_TOKEN_TTL_SECONDS,
    now: datetime | None = None,
    verify_live: bool = True,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Mandatory pre-flight Kaggle authentication check before any upload or kernel push.

    1. Inspects OAuth `~/.kaggle/credentials.json` (plus legacy `kaggle.json` / `KAGGLE_*` env vars).
    2. Calls Kaggle's Python `KaggleApi().authenticate()` (with proactive refresh when `force_refresh=True`
       or the access token is expired or within `min_ttl_seconds`, handling Kaggle CLI 2.2.5's 3-hour
       rollover cleanly).
    3. Re-checks `credentials.json` expiry (requiring remaining TTL `> min_ttl_seconds`) and optionally
       verifies live API auth (`kaggle competitions submissions <COMPETITION> --page-size 1`, timeout 30s).
    4. Fails fast (`sys.exit`) with an explicit `kaggle auth login --force` instruction if expired,
       missing, or unauthenticated so a 3 GB dataset upload never starts with dead auth.
    """
    creds_path, legacy_path = _resolve_kaggle_config_paths(credentials_path, legacy_key_path)
    has_env_auth = bool(
        os.environ.get("KAGGLE_API_TOKEN")
        or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    )
    has_legacy = legacy_path.is_file()
    oauth_info = _read_oauth_credentials(creds_path, now=now)

    if oauth_info is None and not has_legacy and not has_env_auth:
        sys.exit(
            f"Kaggle auth pre-flight failed: no credentials found at {creds_path} or {legacy_path} "
            "and no KAGGLE_* auth env vars set. Run `kaggle auth login --force` before uploading or pushing."
        )
    if oauth_info is not None and oauth_info.get("corrupt") and not has_legacy and not has_env_auth:
        sys.exit(
            f"Kaggle auth pre-flight failed: {creds_path} is not valid JSON. "
            "Run `kaggle auth login --force` to re-authenticate before uploading or pushing."
        )

    ttl_before = oauth_info.get("ttl_seconds") if oauth_info and not oauth_info.get("corrupt") else None
    needs_refresh = bool(
        force_refresh
        or (
            oauth_info is not None
            and not oauth_info.get("corrupt")
            and (
                not oauth_info.get("has_access_token")
                or ttl_before is None
                or ttl_before <= float(min_ttl_seconds)
            )
        )
    )
    if (
        needs_refresh
        and oauth_info is not None
        and not oauth_info.get("has_refresh_token")
        and not has_legacy
        and not has_env_auth
    ):
        sys.exit(
            f"Kaggle auth pre-flight failed: OAuth token in {creds_path} is expired or expiring "
            f"(ttl={ttl_before}) with no refresh_token stored. "
            "Run `kaggle auth login --force` before uploading or pushing."
        )

    api_res: dict[str, Any] | None = None
    try:
        api_res = _authenticate_via_kaggle_api(force_refresh=needs_refresh)
    except (Exception, SystemExit) as exc:
        sys.exit(
            f"Kaggle auth pre-flight failed during KaggleApi().authenticate(): {exc}. "
            "Run `kaggle auth login --force` to re-authenticate before uploading or pushing."
        )

    if api_res is None and not verify_live:
        sys.exit(
            "Kaggle auth pre-flight failed: Kaggle Python API is unavailable and live CLI verification "
            "is disabled. Install Kaggle CLI and run `kaggle auth login --force`."
        )

    # Re-read credentials.json after KaggleApi().authenticate() to confirm rollover succeeded
    oauth_after = _read_oauth_credentials(creds_path, now=now) if oauth_info is not None else None
    ttl_after = oauth_after.get("ttl_seconds") if oauth_after and not oauth_after.get("corrupt") else None
    refreshed = bool((api_res or {}).get("refreshed")) or (
        ttl_before is not None and ttl_after is not None and ttl_after > ttl_before + 60.0
    )

    if (
        oauth_after is not None
        and not has_legacy
        and not has_env_auth
        and (
            oauth_after.get("corrupt")
            or not oauth_after.get("has_access_token")
            or ttl_after is None
            or ttl_after <= float(min_ttl_seconds)
        )
    ):
        sys.exit(
            f"Kaggle auth pre-flight failed: OAuth access token in {creds_path} has insufficient TTL "
            f"(ttl={ttl_after}s <= min_ttl={min_ttl_seconds}s) after refresh attempt. "
            "Run `kaggle auth login --force` to re-authenticate before uploading or pushing."
        )

    if verify_live:
        r = _sh_call("kaggle", "competitions", "submissions", COMPETITION, "--page-size", "1", check=False, timeout=30)
        if r.returncode != 0:
            detail = (r.stdout + r.stderr).strip() or f"exit code {r.returncode}"
            sys.exit(
                f"Kaggle auth pre-flight failed (live API check returned {r.returncode}: {detail}). "
                "Run `kaggle auth login --force` to re-authenticate before uploading or pushing."
            )

    username = (
        str((api_res or {}).get("username") or "")
        or str((oauth_after or {}).get("username") or "")
        or str(os.environ.get("KAGGLE_USERNAME") or "")
    )
    method = (
        "oauth"
        if oauth_after is not None
        else ("env_token" if has_env_auth else ("legacy_key" if has_legacy else str((api_res or {}).get("auth_method") or "cli")))
    )
    ttl_str = f"{ttl_after:.0f}s" if ttl_after is not None else "n/a"
    print(f"[kaggle-auth] OK (method={method}, user={username or 'unknown'}, ttl={ttl_str}, refreshed={refreshed})", flush=True)
    return {
        "authenticated": True,
        "method": method,
        "username": username,
        "refreshed": refreshed,
        "token_ttl_seconds": ttl_after,
    }


def git_commit() -> str:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    return head + ("-dirty" if dirty else "")


def index_dir() -> Path:
    if not (INDEX / "record.json").exists():
        sys.exit(f"{INDEX} holds no complete index (no record.json); build it with pipeline/formula_to_isomer/index.py")
    return INDEX


def reference_dir() -> Path:
    if not (REFERENCE / "record.json").exists():
        sys.exit(f"{REFERENCE} holds no complete reference file (no record.json); build it with pipeline/isomer_rank/reference.py")
    return REFERENCE


def code_dir() -> Path:
    """build/kaggle/code/ with code.zip (the .py files of pipeline/ and clean/, without tests, results and deploy, the
    shipped sets of weights weight_sets/*.json, and declarative profiles pipeline/profiles/*.json) and code.json."""
    files = sorted([
        *(str(f.relative_to(ROOT)) for d in ("pipeline", "clean") for f in (ROOT / d).rglob("*.py")),
        *(str(f.relative_to(ROOT)) for f in WEIGHT_SETS.glob("*.json")),
        *(str(f.relative_to(ROOT)) for f in PROFILES.glob("*.json")),
    ])
    files = [f for f in files if not f.startswith(("pipeline/tests/", "pipeline/results/", "pipeline/deploy/"))]
    CODE.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(CODE / "code.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(ROOT / f, f)
    (CODE / "code.json").write_text(json.dumps({"git_commit": git_commit(), "files": files}, indent=1) + "\n")
    return CODE


def analogue_dir() -> Path:
    """build/kaggle/analogue/: the analogue term's structures.parquet and structures.json, copied (never linked)."""
    files = [ANALOGUE / "structures.parquet", ANALOGUE / "structures.json"]
    if not all(f.exists() for f in files):
        sys.exit(f"{ANALOGUE} holds no structure table; build it with pipeline/isomer_rank/analogue.py structures")
    ANALOGUE_DATASET.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copyfile(f, ANALOGUE_DATASET / f.name)
    return ANALOGUE_DATASET


def embedding_dir(source: Path | None = None) -> Path:
    """build/kaggle/embedding/: the embedding-analogue term's embeddings file (embeddings.npy, keys.npy,
    observation_key.npy, record.json; 563 MB for the whole library), copied (never linked) from `source` (default the
    shared inputs' build/isomer_rank/embedding_library)."""
    src = Path(source) if source is not None else EMBEDDING
    files = [src / f for f in EMBEDDING_FILES]
    if not all(f.exists() for f in files):
        sys.exit(f"{src} holds no embeddings file; build it with pipeline/results/isomer_rank/scripts/reference_embeddings.py (plan, embed, merge, library)")
    EMBEDDING_DATASET.mkdir(parents=True, exist_ok=True)
    for f in files:
        dst = EMBEDDING_DATASET / f.name
        if not dst.exists() or dst.stat().st_size != f.stat().st_size or sha256(dst) != sha256(f):
            shutil.copyfile(f, dst)
    return EMBEDDING_DATASET


def obtainable_dir(source: Path | None = None) -> Path:
    """build/kaggle/obtainable/: npobt's table of keys, coconut_obtainable.parquet, copied (never linked) from `source`
    (default: the built inputs' table, else this checkout's: annotation_kind.default_table), and
    obtainable_manifest.json (its SHA-256 and size, the git commit; no local path, since the dataset is uploaded)."""
    src = Path(source) if source is not None else next((r / OBTAINABLE_TABLE for r in (INPUTS, OUT) if (r / OBTAINABLE_TABLE).is_file()), INPUTS / OBTAINABLE_TABLE)
    if not src.is_file():
        sys.exit(f"{src} is missing; build it with pipeline/results/isomer_rank/scripts/coconut_fields.py obtainable-table, or name it with --obtainable")
    OBTAINABLE_DATASET.mkdir(parents=True, exist_ok=True)
    dst = OBTAINABLE_DATASET / Path(OBTAINABLE_TABLE).name
    shutil.copyfile(src, dst)
    (OBTAINABLE_DATASET / "obtainable_manifest.json").write_text(json.dumps({"git_commit": git_commit(), "built_by": "coconut_fields.py obtainable-table", "files": {
        dst.name: {"sha256": sha256(dst), "bytes": dst.stat().st_size}}}, indent=1) + "\n")
    return OBTAINABLE_DATASET


def sha256(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def wheels() -> list[Path]:
    """The RDKit wheels in build/kaggle/wheels/, one per Python of RDKIT_PYTHONS, downloaded from PyPI when missing (only
    the package name and version go out)."""
    WHEELS.mkdir(parents=True, exist_ok=True)
    for py in RDKIT_PYTHONS:
        tag = f"cp{py.replace('.', '')}"
        if not list(WHEELS.glob(f"rdkit-{RDKIT_VERSION}-{tag}-{tag}-manylinux*_x86_64.whl")):
            sh("uvx", "--from", "pip", "pip", "download", f"rdkit=={RDKIT_VERSION}", "--only-binary=:all:", "--no-deps", "--python-version", py,
               "--platform", "manylinux_2_28_x86_64", "-d", str(WHEELS), "-q")
    found = sorted(WHEELS.glob(f"rdkit-{RDKIT_VERSION}-*.whl"))
    if len(found) != len(RDKIT_PYTHONS):
        sys.exit(f"expected {len(RDKIT_PYTHONS)} RDKit wheels in {WHEELS}, found {[w.name for w in found]}")
    return found


def fast_chem_native_path() -> Path | None:
    """Locate `_fast_chem_native.so` in shared INPUTS, this checkout's OUT, or `pipeline/fast_chem/`."""
    for p in (
        INPUTS / "fast_chem" / FAST_CHEM_SO_NAME,
        OUT / "fast_chem" / FAST_CHEM_SO_NAME,
        ROOT / "pipeline" / "fast_chem" / FAST_CHEM_SO_NAME,
    ):
        if p.is_file():
            return p
    return None


def glacier_files() -> dict:
    """{"glacier_msg.ckpt": its path} when a shipped set holds GLACIER's term (weights.py), its SHA-256 checked against
    pipeline/glacier/__init__.py's; {} otherwise."""
    if not any(b.get("c") for b in shipped_sets()[0].values()):
        return {}
    want = re.search(r'^CHECKPOINT_SHA256 = "([0-9a-f]{64})"', (ROOT / "pipeline" / "glacier" / "__init__.py").read_text(), re.M).group(1)
    if not GLACIER.exists() or sha256(GLACIER) != want:
        sys.exit(f"{GLACIER} is missing or not GLACIER's release checkpoint ({want[:12]}...); run pipeline/glacier/bulk.py install")
    return {GLACIER.name: GLACIER}


def further_checkpoints(weights: str | None) -> list[str]:
    """The checkpoints a set of weights names beyond the shipped `ranker` set's (`ranker_files`: a set whose ranker's
    cosine is the mean of several checkpoints, scorers.checkpoint_mean); with no name, the shipped default set's (since
    18 November 2026 the default is a set of three checkpoints, so the ranker dataset ships them without being asked)."""
    return [f for f in notebook_set(weights).get("ranker_files") or [] if f != checkpoint_name()]


DEFAULT_GLACIER_POS_NAME = "glacier_pos.pt"
DEFAULT_GLACIER_NEG_NAME = "glacier_neg.pt"
DEFAULT_E180_KEYS_NAME = "e180_only_keys.npy"
DEFAULT_FLARE_NAME = "flare.pt"
DEFAULT_FLARE_V2_NAME = "flare_v2.pt"
DEFAULT_COMBINER_V2_NAME = "combiner_v2.json"
DEFAULT_APRIOR_NAME = "aprior_model.json.gz"
DEFAULT_ICEBERG_NAME = "iceberg.pt"
DEFAULT_META_RERANKER_NAME = "meta_reranker.json"
DEFAULT_DEEP_REACH_MMP_LIB_NAME = "coconut_mmp_lib.json"
DEFAULT_DEEP_REACH_PREDICTED_PARENT_STORE_NAME = "coconut_glacier_parents.parquet"
DEFAULT_EXTRA_REFERENCE_PARQUET_NAME = "metasci_clean.parquet"
DEFAULT_SUBFORMULA_RANKER_NAME = "w13c1_subformula_v2_last.pt"
DEFAULT_EXTLIB_GAPFILL_PARQUET_NAME = "extlib_gapfill_0iso.parquet"
FAST_CHEM_SO_NAME = "_fast_chem_native.so"
INDEX_NP_SCORE_NAME = "index_np_score.npy"
INDEX_NP_SCORE_RECORD_NAME = "index_np_score.record.json"
RESERVED_RANKER_NAMES = frozenset({
    "dataset-metadata.json",
    "ranker_manifest.json",
    "ranker_record.json",
    "glacier_msg.ckpt",
    INDEX_NP_SCORE_NAME,
    INDEX_NP_SCORE_RECORD_NAME,
})

# Re-exported directly from pipeline/config.py (single source of truth)
GLACIER_POS_INSTRUMENTS = CFG.GLACIER_POS_INSTRUMENTS
GLACIER_POS_MODES = CFG.GLACIER_POS_MODES
GLACIER_NEG_INSTRUMENTS = CFG.GLACIER_NEG_INSTRUMENTS
GLACIER_NEG_MODES = CFG.GLACIER_NEG_MODES
GLACIER_NULL_ENERGIES = CFG.GLACIER_NULL_ENERGIES
GLACIER_MERGE_MODES = CFG.GLACIER_MERGE_MODES
GLACIER_METRICS = CFG.GLACIER_METRICS
GLACIER_METRIC_SCOPES = CFG.GLACIER_METRIC_SCOPES
LIBRARY_MODES = CFG.LIBRARY_MODES
LIBRARY_METRICS = CFG.LIBRARY_METRICS
FLARE_MODES = CFG.FLARE_MODES
FLARE_INSTRUMENTS = CFG.FLARE_INSTRUMENTS
ADDUCT_WEIGHT_PRESETS = CFG.ADDUCT_WEIGHT_PRESETS
ICEBERG_MODES = CFG.ICEBERG_MODES
ICEBERG_INSTRUMENTS = CFG.ICEBERG_INSTRUMENTS
ICEBERG_METRICS = CFG.ICEBERG_METRICS
ICEBERG_NULL_ENERGIES = CFG.ICEBERG_NULL_ENERGIES
FORMULA_RANK_MODES = CFG.FORMULA_RANK_MODES
GLACIER_NEG_NULL_ENERGIES = CFG.GLACIER_NEG_NULL_ENERGIES
RANKER_COMBINE_MODES = CFG.RANKER_COMBINE_MODES
GLACIER_ION_LOSS_MODES = CFG.GLACIER_ION_LOSS_MODES
E180_LIBRARY_POLICIES = CFG.E180_LIBRARY_POLICIES
DEEP_REACH_STAGE1_MODES = CFG.DEEP_REACH_STAGE1_MODES
W13C1_COND_WEIGHT_MODES = CFG.W13C1_COND_WEIGHT_MODES

STACK_SPECS: tuple[tuple[str, str, object, str], ...] = CFG.STACK_SPECS
_STACK_BY_KEY = {k: (const, default, flag) for const, k, default, flag in STACK_SPECS}
_GLACIER_STACK_KEYS = CFG._GLACIER_STACK_KEYS


ANACROSS_FILE_OPTIONS = ("anacross_checkpoints", "anacross_ref_structs", "anacross_ref_meta")


def anacross_bundle_files(pcfg) -> list[str]:
    """The F7-AnaCross files a local profile names (checkpoints, reference structure table, ref_meta.npz), as
    `PATH:NAME` specs for ranker_dir(anacross_files=...): each is shipped under its own file name, which is what the
    notebook's ANACROSS_* constants name. Exits when a named file is missing: a partial bundle would only fail on
    Kaggle."""
    out: list[str] = []
    missing: list[str] = []
    for key in ANACROSS_FILE_OPTIONS:
        val = getattr(pcfg, key, None)
        for v in ([val] if isinstance(val, (str, Path)) else list(val or [])):
            if not v:
                continue
            if Path(v).is_file():
                out.append(f"{Path(v)}:{Path(v).name}")
            else:
                missing.append(str(v))
    if missing:
        sys.exit(f"anacross: the profile names files that do not exist (install them first): {missing}")
    return out


def c3_placer_bundle_files(pcfg) -> list[str]:
    """The W16 Class 3 placer's bundle config and every file it names (`live_stage.bundle_files`: checkpoint with its
    SHA-256 checked, enabled generators' files), as `PATH:NAME` specs shipped under their own names beside the
    AnaCross files; the live stage resolves them by name under /kaggle/input. Exits when one is missing."""
    val = getattr(pcfg, "c3_placer_config", None)
    if not val:
        return []
    import subprocess

    # In a child interpreter: this module imports only pipeline.paths and pipeline.config (test_phase0_foundation).
    code = ("import json, sys; from pipeline.c3_placer.live_stage import bundle_files; "
            "print(json.dumps([str(p) for p in bundle_files(sys.argv[1])]))")
    r = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(ROOT)!r}); {code}", str(val)],
                       capture_output=True, text=True, cwd=str(ROOT))
    if r.returncode != 0:
        sys.exit(f"c3_placer: {(r.stderr.strip().splitlines() or ['bundle check failed'])[-1]}")
    files = [Path(x) for x in json.loads(r.stdout.strip().splitlines()[-1])]
    return [f"{p}:{p.name}" for p in files]


def idf_modcos_bundle_files(pcfg) -> list[str]:
    """The W18B IDF-ModCos-Ana IDF tables NPZ (`idf_tables.npz`, 0.23 MB), as a `PATH:NAME` spec shipped beside
    the AnaCross files in the ranker dataset. Exits when a named file is missing."""
    val = getattr(pcfg, "idf_modcos_tables", None)
    if not val:
        return []
    p = Path(val)
    if not p.is_file():
        sys.exit(f"idf_modcos_ana: idf_modcos_tables file does not exist (install it first): {p}")
    return [f"{p}:{p.name}"]


def fiora_v2_bundle_files(pcfg) -> list[str]:
    """The W18B FIORA-timsTOF v2 forward-physics checkpoint (`fiora_timstof_best.pt`, 122.3 MB), as a `PATH:NAME`
    spec shipped beside the AnaCross files in the ranker dataset. Exits when the named file is missing."""
    val = getattr(pcfg, "fiora_v2_checkpoint", None)
    if not val:
        return []
    p = Path(val)
    if not p.is_file():
        sys.exit(f"fiora_v2: fiora_v2_checkpoint file does not exist (install it first): {p}")
    return [f"{p}:{p.name}"]


def fiora_g3_bundle_files(pcfg) -> list[str]:
    """The W29A FIORA-Graphormer v3 Stage-1.5 checkpoint (`fiora_g3_s15_best.pt`, 211 MB), as a `PATH:NAME`
    spec shipped beside the AnaCross files in the ranker dataset. Exits when the named file is missing."""
    val = getattr(pcfg, "fiora_g3_checkpoint", None)
    if not val:
        return []
    p = Path(val)
    if not p.is_file():
        sys.exit(f"fiora_g3: fiora_g3_checkpoint file does not exist (install it first): {p}")
    return [f"{p}:{p.name}"]


def extra_forward_bundle_files(pcfg) -> list[str]:
    """The W36A declarative `extra_forward_spec/v1` JSON and every model checkpoint `.pt` it names, as
    `PATH:NAME` specs shipped in the ranker dataset. Uses stdlib only (import-hygiene invariant) and
    fails closed if the spec, any checkpoint, or any pinned SHA-256 is missing or mismatched."""
    val = getattr(pcfg, "extra_forward_spec", None)
    if not val:
        return []
    spec_p = Path(val)
    if not spec_p.is_file():
        sys.exit(f"extra_forward: extra_forward_spec file does not exist (install it first): {spec_p}")
    try:
        spec = json.loads(spec_p.read_text(encoding="utf-8"))
    except Exception as exc:
        sys.exit(f"extra_forward: {spec_p} is not valid JSON: {exc}")
    if not isinstance(spec, dict) or spec.get("schema_version") != "extra_forward_spec/v1":
        sys.exit(f"extra_forward: {spec_p} must have schema_version='extra_forward_spec/v1'")
    models = spec.get("models")
    if not isinstance(models, list) or not models:
        sys.exit(f"extra_forward: {spec_p} requires a non-empty 'models' list")

    out: list[str] = [f"{spec_p}:{spec_p.name}"]
    seen_names: set[str] = {spec_p.name}
    seen_res: set[Path] = {spec_p.resolve()}
    for mcfg in models:
        if not isinstance(mcfg, dict) or not mcfg.get("checkpoint"):
            sys.exit(f"extra_forward: invalid model entry in {spec_p}: {mcfg!r}")
        mid = str(mcfg.get("id", "<unnamed>"))
        ckpt = _resolve_dreams_bundle_asset(mcfg["checkpoint"], spec_p.parent)
        if ckpt is None or not ckpt.is_file():
            sys.exit(
                f"extra_forward: model {mid!r} checkpoint does not exist (install it first): {mcfg['checkpoint']}"
            )
        exp_sha = str(mcfg.get("sha256") or "").strip().lower()
        if exp_sha:
            actual_sha = sha256(ckpt)
            if actual_sha != exp_sha:
                sys.exit(
                    f"extra_forward: model {mid!r} SHA-256 mismatch on {ckpt}: "
                    f"got {actual_sha}, expected {exp_sha}"
                )
        res = ckpt.resolve()
        if res in seen_res:
            continue
        if ckpt.name in seen_names:
            sys.exit(f"extra_forward: duplicate checkpoint basename {ckpt.name!r} in {spec_p}")
        seen_res.add(res)
        seen_names.add(ckpt.name)
        out.append(f"{ckpt}:{ckpt.name}")
    return out


MASS_VNP_ASSET_FILES: tuple[str, ...] = ("clean_parents.parquet", "lib_consensus.npz", "rxn_logodds.json")
MASS_VNP_OPTIONAL_FILES: tuple[str, ...] = ("cascades_2step.json",)


def mass_vnp_bundle_files(pcfg) -> list[str]:
    """The W19A/W20C exact-mass VNP assets (`clean_parents.parquet`, `lib_consensus.npz`, `rxn_logodds.json`,
    plus optional `cascades_2step.json`), as `PATH:NAME` specs shipped in the ranker dataset. Exits when dir or
    any required file is missing."""
    val = getattr(pcfg, "mass_vnp_dir", None)
    if not val:
        return []
    d = Path(val)
    if not d.is_dir():
        sys.exit(f"mass_vnp: mass_vnp_dir does not exist or is not a directory: {d}")
    out: list[str] = []
    for fn in MASS_VNP_ASSET_FILES:
        p = d / fn
        if not p.is_file():
            sys.exit(f"mass_vnp: required asset {fn!r} missing under {d}")
        out.append(f"{p}:{fn}")
    for fn in MASS_VNP_OPTIONAL_FILES:
        p = d / fn
        if p.is_file():
            out.append(f"{p}:{fn}")
    return out


DREAMS_ANA_ASSET_KEYS: tuple[str, ...] = ("index", "dreams_ckpt", "ms2ds_ckpt", "ms2ds_settings")


def _resolve_dreams_bundle_asset(raw_val: Any, cfg_dir: Path) -> Path | None:
    raw = str(raw_val or "").strip()
    if not raw:
        return None
    for prefix, base in (("$INPUTS/", INPUTS), ("$ROOT/", ROOT), ("$OUT/", OUT)):
        if raw.startswith(prefix):
            rel = raw[len(prefix):]
            cand = base / rel
            if cand.is_file():
                return cand
            if prefix == "$INPUTS/" and (OUT / rel).is_file():
                return OUT / rel
            return None
    p = Path(raw)
    if p.is_absolute():
        return p if p.is_file() else None
    for cand in (cfg_dir / raw, cfg_dir / p.name, ROOT / raw, INPUTS / raw, OUT / raw):
        if cand.is_file():
            return cand
    return None


def dreams_ana_bundle_files(pcfg) -> list[str]:
    """The W18B/W18C DreaMS-Ana v2 config JSON and every asset file it names (`index` single-file `.npz`,
    `dreams_ckpt`, `ms2ds_ckpt`, `ms2ds_settings`), as `PATH:NAME` specs shipped beside the AnaCross files in the
    ranker dataset. Exits when any file is missing, is a directory, or names a disallowed NIST/CASMI file."""
    val = getattr(pcfg, "dreams_ana_config", None)
    if not val:
        return []
    cfg_p = Path(val)
    if not cfg_p.is_file():
        sys.exit(f"dreams_ana: dreams_ana_config file does not exist (install it first): {cfg_p}")
    try:
        cfg_data = json.loads(cfg_p.read_text(encoding="utf-8"))
    except Exception as exc:
        sys.exit(f"dreams_ana: {cfg_p} is not valid JSON: {exc}")
    if not isinstance(cfg_data, dict) or not cfg_data.get("index"):
        sys.exit(f"dreams_ana: {cfg_p} must be a JSON object with a non-empty 'index' file path")

    specs: list[str] = [f"{cfg_p}:{cfg_p.name}"]
    seen_res: set[Path] = {cfg_p.resolve()}
    seen_names: set[str] = {cfg_p.name}
    for key in DREAMS_ANA_ASSET_KEYS:
        raw = cfg_data.get(key)
        if not raw:
            continue
        asset = _resolve_dreams_bundle_asset(raw, cfg_p.parent)
        if asset is None or not asset.is_file():
            sys.exit(
                f"dreams_ana: asset {key}={raw!r} named by {cfg_p} does not exist as a regular file "
                "(directories are skipped by Kaggle upload; bundle a single-file .npz index)"
            )
        low_name = asset.name.lower()
        if "nist" in low_name or "casmi" in low_name:
            sys.exit(f"dreams_ana: refusing disallowed asset filename {asset.name!r} in {cfg_p}")
        res = asset.resolve()
        if res in seen_res:
            continue
        if asset.name in seen_names:
            sys.exit(f"dreams_ana: duplicate bundle filename {asset.name!r} in {cfg_p}")
        seen_res.add(res)
        seen_names.add(asset.name)
        specs.append(f"{asset}:{asset.name}")
    return specs


def parse_file_spec(spec: Path | str, default_name: str, flag: str) -> tuple[Path, str]:
    """Parse `PATH` or `PATH:DEST_NAME` into `(source_path, dest_filename)` for bundling into build/kaggle/ranker/."""
    if isinstance(spec, Path):
        src, dest = spec, default_name
    else:
        raw = str(spec)
        if ":" in raw and not Path(raw).exists():
            left, right = raw.rsplit(":", 1)
            src, dest = Path(left), right
        else:
            src, dest = Path(raw), default_name
    if (
        not dest
        or dest in (".", "..")
        or Path(dest).name != dest
        or any(ch in dest for ch in ("/", "\\", "*", "?", "[", "]"))
    ):
        sys.exit(f"{flag} {spec!r}: destination filename {dest!r} must be a plain filename (no path separators or glob characters)")
    if dest in RESERVED_RANKER_NAMES:
        sys.exit(f"{flag} {spec!r}: destination filename {dest!r} is reserved")
    if not src.is_file():
        sys.exit(f"{flag}: {src} is missing")
    return src, dest


SPECIALIST_FILES: tuple[str, ...] = ("monotone_logistic.json", "monotone_hgbr.joblib", "specialist.record.json")
# The NumPy trees of Reach v3: bundled when the directory has them, and then the loader never unpickles the joblib copy.
# A directory without them (the Reach v2 specialist) bundles the three files as before.
SPECIALIST_OPTIONAL_FILES: tuple[str, ...] = ("monotone_hgbr.json",)
SHIFT_SPECIALIST_FILES: tuple[str, ...] = ("monotone_logistic.json", "monotone_hgbr.json", "specialist.record.json")
SHIFT_SPECIALIST_PREFIX = "shift_"


def specialist_bundle_files(sp_dir: Path | str) -> dict[str, Path]:
    """The files of a LocalIsomerSpecialist directory that the ranker dataset bundles, by destination name."""
    sp_dir = Path(sp_dir)
    if not sp_dir.is_dir():
        sys.exit(f"--deep-reach-specialist-dir: {sp_dir} is not a directory")
    out: dict[str, Path] = {}
    for sp_name in SPECIALIST_FILES:
        if not (sp_dir / sp_name).is_file():
            sys.exit(f"--deep-reach-specialist-dir: missing required file {sp_dir / sp_name}")
        out[sp_name] = sp_dir / sp_name
    for sp_name in SPECIALIST_OPTIONAL_FILES:
        if (sp_dir / sp_name).is_file():
            out[sp_name] = sp_dir / sp_name
    return out


def shift_specialist_bundle_files(sp_dir: Path | str) -> dict[str, Path]:
    """Pure-NumPy `#36` v1_shift specialist files bundled under distinct `shift_*` names (zero joblib)."""
    sp_dir = Path(sp_dir)
    if not sp_dir.is_dir():
        sys.exit(f"--deep-reach-shift-specialist-dir: {sp_dir} is not a directory")
    out: dict[str, Path] = {}
    for sp_name in SHIFT_SPECIALIST_FILES:
        if not (sp_dir / sp_name).is_file():
            sys.exit(f"--deep-reach-shift-specialist-dir: missing required pure-NumPy file {sp_dir / sp_name}")
        out[f"{SHIFT_SPECIALIST_PREFIX}{sp_name}"] = sp_dir / sp_name
    return out


MULTICOND_SPECIALIST_PREFIX = "multicond_"
DEFAULT_DEEP_REACH_BAYES_ALLOCATOR_NAME = "lf_armB_cap3_rk15_nonsealed.json"


def multicond_specialist_bundle_files(sp_dir: Path | str) -> dict[str, Path]:
    """Pure-NumPy `T15` MultiCondSpecialist v3 files bundled under distinct `multicond_*` names (zero joblib)."""
    sp_dir = Path(sp_dir)
    if not sp_dir.is_dir():
        sys.exit(f"--deep-reach-multicond-specialist-dir: {sp_dir} is not a directory")
    out: dict[str, Path] = {}
    for sp_name in SHIFT_SPECIALIST_FILES:
        if not (sp_dir / sp_name).is_file():
            sys.exit(f"--deep-reach-multicond-specialist-dir: missing required pure-NumPy file {sp_dir / sp_name}")
        out[f"{MULTICOND_SPECIALIST_PREFIX}{sp_name}"] = sp_dir / sp_name
    return out


def ranker_dir(weights: str | None = None, np_scores: Path | str | None = None,
               glacier_pos_file: Path | str | None = None, glacier_neg_file: Path | str | None = None,
               omit_legacy_glacier: bool = False, index_np_score_file: Path | str | None = None,
               e180_exclude_keys_file: Path | str | None = None,
               extra_ranker_files: list[Path | str] | None = None,
               flare_file: Path | str | None = None,
               flare_v2_file: Path | str | None = None,
               spectral_combiner_v2_file: Path | str | None = None,
               aprior_model_file: Path | str | None = None,
               iceberg_file: Path | str | None = None,
               meta_reranker_file: Path | str | None = None,
               deep_reach_mmp_lib_file: Path | str | None = None,
               deep_reach_specialist_dir: Path | str | None = None,
               deep_reach_shift_specialist_dir: Path | str | None = None,
               deep_reach_multicond_specialist_dir: Path | str | None = None,
               deep_reach_bayes_allocator_file: Path | str | None = None,
               deep_reach_predicted_parent_store_file: Path | str | None = None,
               extra_reference_parquet_file: Path | str | None = None,
               subformula_ranker_file: Path | str | None = None,
               w13c1_extra_checkpoints: list[Path | str] | None = None,
               extlib_gapfill_parquet_file: Path | str | None = None,
               anacross_files: list[Path | str] | None = None) -> Path:
    """build/kaggle/ranker/: the checkpoint, its record, GLACIER's checkpoint (when the term is shipped), the RDKit
    wheels (copies, never links) and ranker_manifest.json; when the set `weights` (default: the shipped default set) names
    several checkpoints, each further checkpoint and its record (<stem>_record.json) too; when `np_scores` is given,
    copies it as np_scores.parquet beside them; when `index_np_score_file` is given, copies `index_np_score.npy` and its
    required companion `index_np_score.record.json` (checking its SHA-256) and hashes both into ranker_manifest.json; when
    `glacier_pos_file` / `glacier_neg_file` (`PATH` or `PATH:DEST_NAME`) are given, bundles them as real copies and hashes
    them into ranker_manifest.json (with `omit_legacy_glacier=True` omitting glacier_msg.ckpt only when both pos and neg
    checkpoints are bundled); `e180_exclude_keys_file` and `extra_ranker_files` (`PATH` or `PATH:DEST_NAME`) bundle
    Wave 2 assets (e.g. `e180_only_keys.npy` and `ranker_v2_clean.pt`) as real copies; `anacross_files` (`PATH` or
    `PATH:DEST_NAME`) bundles the F7-AnaCross checkpoints, reference structure table and ref_meta.npz."""
    if omit_legacy_glacier and not (glacier_pos_file and glacier_neg_file):
        sys.exit("--omit-legacy-glacier requires both --glacier-pos-file and --glacier-neg-file")
    ckpt = checkpoint_name()
    src, rec_path = RANKER / ckpt, RANKER / record_name(ckpt)
    if not rec_path.exists() or not src.exists():
        sys.exit(f"{RANKER} holds no installed {ckpt}; run pipeline/isomer_rank/contrastive.py install")
    record = json.loads(rec_path.read_text())
    RANKER_DATASET.mkdir(parents=True, exist_ok=True)
    gfiles = {} if omit_legacy_glacier else glacier_files()
    files = {ckpt: src, "ranker_record.json": rec_path, **gfiles, **{w.name: w for w in wheels()}}
    if RANKER.resolve() == (INPUTS / "isomer_rank" / "ranker").resolve():
        fc_so = fast_chem_native_path()
        if fc_so is not None:
            files[FAST_CHEM_SO_NAME] = fc_so
    if np_scores is not None:
        np_src = Path(np_scores)
        if not np_src.is_file():
            sys.exit(f"{np_src} is missing: pass a precomputed np_scores.parquet sidecar to --np-scores")
        files["np_scores.parquet"] = np_src
    ins_record = None
    if index_np_score_file is not None:
        ins_src = Path(index_np_score_file)
        if not ins_src.is_file():
            sys.exit(f"{ins_src} is missing: pass a precomputed index_np_score.npy to --index-np-score-file")
        ins_rec = ins_src.with_name(f"{ins_src.stem}.record.json")
        if not ins_rec.is_file():
            sys.exit(f"{ins_rec} is missing: build index_np_score.npy and its companion .record.json with pipeline/isomer_rank/build_index_np_score.py")
        try:
            ins_record = json.loads(ins_rec.read_text())
        except Exception as exc:
            sys.exit(f"{ins_rec} is not valid JSON: {exc}")
        if not isinstance(ins_record, dict) or not ins_record.get("npy_sha256"):
            sys.exit(f"{ins_rec} must be a JSON object containing 'npy_sha256'")
        files[INDEX_NP_SCORE_NAME] = ins_src
        files[INDEX_NP_SCORE_RECORD_NAME] = ins_rec
    # Parse optional extra ranker checkpoints first so a branch checkpoint (e.g. ranker_v2_clean.pt) can satisfy further_checkpoints(weights)
    extra_ckpt_map: dict[str, Path] = {}
    for spec in extra_ranker_files or ():
        e_src, e_dest = parse_file_spec(spec, Path(str(spec).split(":")[0]).name, "--extra-ranker-file")
        if e_dest in extra_ckpt_map or e_dest in files:
            sys.exit(f"--extra-ranker-file: destination filename {e_dest!r} collides with another file in the ranker dataset")
        extra_ckpt_map[e_dest] = e_src
    w_block = notebook_set(weights)
    expected_shas = dict(zip(w_block.get("ranker_files") or (), w_block.get("ranker_sha256s") or ()))
    records = {ckpt: record}
    for extra in further_checkpoints(weights):
        if extra in extra_ckpt_map:
            files[extra] = extra_ckpt_map.pop(extra)
            continue
        search_dirs = [RANKER]
        out_ranker = OUT / "isomer_rank" / "ranker"
        if RANKER.resolve() == (INPUTS / "isomer_rank" / "ranker").resolve() and out_ranker.resolve() != RANKER.resolve():
            search_dirs.append(out_ranker)
        e_src = next((d / extra for d in search_dirs if (d / extra).exists()), RANKER / extra)
        e_rec = e_src.parent / record_name(extra)
        if not e_src.exists() or (not e_rec.exists() and extra not in expected_shas):
            sys.exit(f"{RANKER} holds no installed {extra}; run pipeline/isomer_rank/contrastive.py install --name {extra} or pass --extra-ranker-file PATH:{extra}")
        files[extra] = e_src
        if e_rec.exists():
            files[f"{Path(extra).stem}_record.json"] = e_rec
            records[extra] = json.loads(e_rec.read_text())
    for e_dest, e_src in extra_ckpt_map.items():
        files[e_dest] = e_src
    for spec, default_name, flag in (
        (glacier_pos_file, DEFAULT_GLACIER_POS_NAME, "--glacier-pos-file"),
        (glacier_neg_file, DEFAULT_GLACIER_NEG_NAME, "--glacier-neg-file"),
        (e180_exclude_keys_file, DEFAULT_E180_KEYS_NAME, "--e180-exclude-keys-file"),
        (flare_file, DEFAULT_FLARE_NAME, "--flare-file"),
        (flare_v2_file, DEFAULT_FLARE_V2_NAME, "--flare-v2-file"),
        (spectral_combiner_v2_file, DEFAULT_COMBINER_V2_NAME, "--spectral-combiner-v2-file"),
        (aprior_model_file, DEFAULT_APRIOR_NAME, "--aprior-model-file"),
        (iceberg_file, DEFAULT_ICEBERG_NAME, "--iceberg-file"),
        (meta_reranker_file, DEFAULT_META_RERANKER_NAME, "--meta-reranker-file"),
        (deep_reach_mmp_lib_file, DEFAULT_DEEP_REACH_MMP_LIB_NAME, "--deep-reach-mmp-lib-file"),
        (deep_reach_predicted_parent_store_file, DEFAULT_DEEP_REACH_PREDICTED_PARENT_STORE_NAME, "--deep-reach-predicted-parent-store"),
        (extra_reference_parquet_file, DEFAULT_EXTRA_REFERENCE_PARQUET_NAME, "--extra-reference-parquet-file"),
        (subformula_ranker_file, DEFAULT_SUBFORMULA_RANKER_NAME, "--subformula-ranker-file"),
        (extlib_gapfill_parquet_file, DEFAULT_EXTLIB_GAPFILL_PARQUET_NAME, "--extlib-gapfill-parquet-file"),
        (deep_reach_bayes_allocator_file, DEFAULT_DEEP_REACH_BAYES_ALLOCATOR_NAME, "--deep-reach-bayes-allocator-file"),
    ):
        if spec is None:
            continue
        g_src, g_dest = parse_file_spec(spec, default_name, flag)
        if g_dest in files:
            sys.exit(f"{flag}: destination filename {g_dest!r} collides with another file in the ranker dataset")
        files[g_dest] = g_src
    if w13c1_extra_checkpoints:
        for extra_spec in w13c1_extra_checkpoints:
            e_raw = str(extra_spec)
            e_def = Path(e_raw.split(":", 1)[0]).name
            g_src, g_dest = parse_file_spec(extra_spec, e_def, "--w13c1-extra-checkpoints")
            if g_dest in files:
                sys.exit(f"--w13c1-extra-checkpoints: destination filename {g_dest!r} collides with another file in the ranker dataset")
            files[g_dest] = g_src
    for an_spec in anacross_files or ():
        g_src, g_dest = parse_file_spec(an_spec, Path(str(an_spec).split(":", 1)[0]).name, "--anacross-files")
        if g_dest in files:
            if files[g_dest].resolve() == g_src.resolve():
                continue
            sys.exit(f"anacross: destination filename {g_dest!r} collides with another file in the ranker dataset")
        if not g_src.is_file():
            sys.exit(f"anacross: {g_src} is missing")
        files[g_dest] = g_src
    if deep_reach_specialist_dir is not None:
        for sp_name, sp_src in specialist_bundle_files(deep_reach_specialist_dir).items():
            if sp_name in files:
                sys.exit(f"--deep-reach-specialist-dir: filename {sp_name!r} collides with another file in the ranker dataset")
            files[sp_name] = sp_src
    if deep_reach_shift_specialist_dir is not None:
        for sp_name, sp_src in shift_specialist_bundle_files(deep_reach_shift_specialist_dir).items():
            if sp_name in files:
                sys.exit(f"--deep-reach-shift-specialist-dir: filename {sp_name!r} collides with another file in the ranker dataset")
            files[sp_name] = sp_src
    if deep_reach_multicond_specialist_dir is not None:
        for sp_name, sp_src in multicond_specialist_bundle_files(deep_reach_multicond_specialist_dir).items():
            if sp_name in files:
                sys.exit(f"--deep-reach-multicond-specialist-dir: filename {sp_name!r} collides with another file in the ranker dataset")
            files[sp_name] = sp_src
    for old in RANKER_DATASET.iterdir():
        if old.is_file() and old.name not in files and old.name != "dataset-metadata.json":
            old.unlink()
    for name, path in files.items():
        dst = RANKER_DATASET / name
        if not dst.exists() or dst.stat().st_size != path.stat().st_size or sha256(dst) != sha256(path):
            shutil.copyfile(path, dst)
    hashes = {name: sha256(RANKER_DATASET / name) for name in files}
    for name, rec in records.items():
        if hashes[name] != rec["copy"]["sha256"]:
            sys.exit(f"{RANKER_DATASET / name} is not the installed checkpoint ({rec['copy']['sha256'][:12]}...)")
    if ins_record is not None and hashes[INDEX_NP_SCORE_NAME] != ins_record["npy_sha256"]:
        sys.exit(
            f"{RANKER_DATASET / INDEX_NP_SCORE_NAME} SHA-256 ({hashes[INDEX_NP_SCORE_NAME][:12]}...) "
            f"does not match its record ({ins_record['npy_sha256'][:12]}...)"
        )
    for name, want_sha in expected_shas.items():
        if name in hashes and hashes[name] != want_sha:
            sys.exit(f"{RANKER_DATASET / name} SHA-256 ({hashes[name][:12]}...) does not match set {w_block['name']!r} ({want_sha[:12]}...)")
    (RANKER_DATASET / "ranker_manifest.json").write_text(json.dumps({"git_commit": git_commit(), "rdkit": RDKIT_VERSION, "pythons": list(RDKIT_PYTHONS),
                                                                     "files": {n: {"sha256": h, "bytes": (RANKER_DATASET / n).stat().st_size} for n, h in hashes.items()}},
                                                                    indent=1) + "\n")
    return RANKER_DATASET


def shipped_sets() -> tuple[dict, str]:
    """(the shipped sets of weights, the default's name), read from weight_sets/ as pipeline/isomer_rank/weights.py
    reads them (COMBINER, DEFAULT)."""
    sets = {f.stem: json.loads(f.read_text()) for f in sorted(WEIGHT_SETS.glob("*.json")) if not f.stem.startswith("_")}
    return sets, json.loads((WEIGHT_SETS / "_stage.json").read_text())["default"]


JOIN = "+"  # shipped sets combined by name (pipeline/isomer_rank/combiner.py, JOIN and combined), named here so that this script imports nothing of the pipeline
LETTERS = ("a", "b", "c", "f", "l", "an", "np", "np_annotated", "np_pubchem_only", "npflag", "npobt", "e", "ba")  # the weights of the scorers (combiner.WEIGHT's values)
OWN = ("extends", "fitted_on", "provenance")  # a part's entries that are not its weights or constants


def notebook_set(name: str | None) -> dict:
    """The set of weights the notebook runs (the given name, or the shipped DEFAULT), its base merged under it; or
    shipped sets combined by name, joined by JOIN (`ranker-glacier+ranker-fragments-analogues`), as combiner.combined
    merges them: the base's entries and each part's own. Stops on an unknown set, and on a combined name the stage
    would refuse: fewer than two different parts, a part that does not extend the same base, two parts that weigh the
    same scorer or name a constant differently. What the merge holds decides the datasets attached (push_notebook)."""
    sets, default = shipped_sets()
    name = default if name is None else name
    if JOIN not in name:
        if name not in sets:
            sys.exit(f"no set of weights named {name!r}: one of {sorted(sets)}")
        block = sets[name]
        return {**(sets[block["extends"]] if "extends" in block else {}), **block, "name": name}
    parts = name.split(JOIN)
    if len(parts) < 2 or len(set(parts)) != len(parts) or not all(parts):
        sys.exit(f"{name!r}: sets are combined as two or more different names joined by {JOIN!r}")
    unknown = [p for p in parts if p not in sets]
    if unknown:
        sys.exit(f"{name!r}: no set of weights named {unknown[0]!r}: one of {sorted(sets)}")
    bases = {sets[p].get("extends") for p in parts}
    if len(bases) != 1 or None in bases:
        sys.exit(f"{name!r}: only sets that extend the same base combine")
    out, owner = dict(sets[bases.pop()]), {}
    for p in parts:
        for k, v in sets[p].items():
            if k in OWN:
                continue
            if k in owner and (k in LETTERS or out[k] != v):
                sys.exit(f"{name!r}: {owner[k]!r} and {p!r} both name {k!r}")
            out[k] = v
            owner.setdefault(k, p)
    return {**out, "name": name, "combined_from": parts}


def attached(w: dict) -> list[str]:
    """The datasets (DATASETS' names) the notebook of the set `w` (notebook_set) attaches: the ranker's, which holds
    GLACIER's checkpoint too, for a set with the ranker's weight b; the analogue structures' for a set with the
    analogue weight an; the embeddings file's for a set with e; npobt's table's for a set with npobt; the index, the
    reference spectra and the code always."""
    want = {"ranker": "b", "analogue": "an", "embedding": "e", "obtainable": "npobt"}  # a dataset attached only for a set with that weight
    return [name for name in DATASETS if name not in want or w.get(want[name])]


SHARE_LIMIT = "annotated-first"  # notebook.py's SHARE for the limit of a share of 0


def share_value(text: str | None):
    """--share as notebook.py's SHARE: None, "annotated-first", or a number strictly between 0 and 1."""
    if text is None or text == SHARE_LIMIT:
        return text
    try:
        q = float(text)
    except ValueError:
        sys.exit(f"--share {text!r}: a number strictly between 0 and 1, or {SHARE_LIMIT}")
    if not 0.0 < q < 1.0:
        sys.exit(f"--share {text!r}: a number strictly between 0 and 1, or {SHARE_LIMIT}")
    return q


def validate_stack_options(stack_options: dict | None, weights_block: dict | None = None) -> dict:
    """Validate opt-in notebook stack options via `pipeline/config.py` and return only non-default entries."""
    try:
        return CFG.validate_stack_options(stack_options, weights_block=weights_block)
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(str(exc))


def stack_options_from_args(a: argparse.Namespace) -> dict:
    """Extract non-default notebook stack options from `--profile` + repeatable `--set KEY=VALUE` overrides."""
    try:
        pcfg = CFG.PipelineConfig.from_args(a, kaggle_mode=True)
        return pcfg.to_stack_options()
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(str(exc))


def commit_smoke_value(n) -> int | None:
    """--commit-smoke-n as notebook.py's COMMIT_SMOKE_N: None or a non-negative integer (0 = instant placeholder commit)."""
    if n is None:
        return None
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        sys.exit(f"--commit-smoke-n {n!r}: non-negative integer >= 0")
    return int(n)


def probe_value(probe: str | None, shuffle_seed: int | None):
    """--probe as notebook.py's PROBE: None or one of PROBES, with the seed pipeline/submission.py check_probe asks for."""
    if probe is None:
        return None
    if probe not in PROBES:
        sys.exit(f"--probe {probe!r}: one of {', '.join(PROBES)}")
    if probe not in NO_SEED_PROBES and shuffle_seed is None:
        sys.exit(f"--probe {probe} needs --shuffle-seed N")
    if probe in NO_SEED_PROBES and shuffle_seed is not None:
        sys.exit(f"--probe {probe} takes no --shuffle-seed")
    return probe


def notebook_source(weights: str | None, shuffle_seed: int | None = None, share=None,
                    stack_options: dict | None = None, commit_smoke_n: int | None = None, probe: str | None = None) -> str:
    """pipeline/deploy/notebook.py with its WEIGHTS line set when a set is named, its SHUFFLE_SEED line when a seed is,
    its SHARE line when a share is (share_value's), its COMMIT_SMOKE_N line when a commit smoke cap is set, and any
    non-default Wave 1 stack constants patched."""
    source = (Path(__file__).parent / "notebook.py").read_text()
    smoke_n = commit_smoke_value(commit_smoke_n)
    for name, value, flag in (("WEIGHTS", weights, "--weights"), ("SHUFFLE_SEED", shuffle_seed, "--shuffle-seed"),
                              ("PROBE", probe_value(probe, shuffle_seed), "--probe"),
                              ("SHARE", share, "--share"), ("COMMIT_SMOKE_N", smoke_n, "--commit-smoke-n")):
        if value is None:
            continue
        source, n = re.subn(rf"^{name} = None\b.*$", f"{name} = {value!r}  # set by kaggle_upload.py notebook {flag}", source, count=1, flags=re.M)
        if n != 1:
            sys.exit(f"notebook.py has no `{name} = None` line to set")
    eff_stack = dict(stack_options) if stack_options else {}
    if probe == "preshortlist-rescues-only":
        eff_stack["shortlist_zero_prior_probe"] = True
    elif eff_stack.get("shortlist_zero_prior_probe"):
        sys.exit("shortlist_zero_prior_probe=True requires --probe preshortlist-rescues-only (and --variant NAME)")
    active = validate_stack_options(eff_stack or None, notebook_set(weights) if eff_stack else None)
    for const, key, _, flag in STACK_SPECS:
        if key not in active:
            continue
        value = active[key]
        source, n = re.subn(rf"^{const} = .*$", f"{const} = {value!r}  # set by kaggle_upload.py notebook {flag}", source, count=1, flags=re.M)
        if n != 1:
            sys.exit(f"notebook.py has no `{const} = ...` line to set")
    return source


def status(ref: str) -> dict | None:
    """Kaggle's status of a dataset; None when it does not exist (Kaggle answers 403 or 404 for that)."""
    r = sh("kaggle", "datasets", "status", ref, "--format", "json", check=False)
    if r.returncode != 0:
        if re.search(r"not found|404|403|forbidden|does not exist", (r.stdout + r.stderr).lower()):
            return None
        sys.exit(r.stdout + r.stderr)
    return json.loads(r.stdout)


def write_metadata(directory: Path, text: str) -> None:
    """The dataset's dataset-metadata.json in the directory uploaded, written only when it differs. The index and the
    reference spectra are uploaded from where they are, the shared inputs (pipeline/paths.py): a directory there is never
    written from a worktree, and on the main checkout it is read-only (paths.py freeze), so a different file stops."""
    meta = directory / "dataset-metadata.json"
    if meta.exists() and meta.read_text() == text:
        return
    d = directory.resolve()
    if (d.is_relative_to(INPUTS.resolve()) and not d.is_relative_to(OUT.resolve())) or not os.access(d, os.W_OK):
        sys.exit(f"{meta} would change ({'missing' if not meta.exists() else 'another dataset or user'}) but {directory} is a shared input: "
                 "upload from the main checkout after `chmod u+w` of that directory (and `pipeline/paths.py freeze` after), or from a copy")
    meta.write_text(text)


_AUTH_VERIFIED_IN_MAIN = False


def upload(name: str, directory: Path, wait_minutes: int, *, check_auth: bool | None = None) -> None:
    should_check = check_auth if check_auth is not None else (not _AUTH_VERIFIED_IN_MAIN and sh is _DEFAULT_SH)
    if should_check:
        check_kaggle_auth()
    ref = f"{kaggle_user()}/{DATASETS[name]}"
    write_metadata(directory, json.dumps({"title": DATASETS[name], "id": ref, "licenses": [{"name": "other"}]}, indent=1) + "\n")
    before = status(ref)
    t0 = time.time()
    if before is None:  # private unless --public is passed
        r = sh("kaggle", "datasets", "create", "-p", str(directory), "--keep-tabular", "--dir-mode", "skip", "--ignore-patterns", "*.log", check=False)
        wanted = 1
    else:
        r = sh("kaggle", "datasets", "version", "-p", str(directory), "--keep-tabular", "--dir-mode", "skip", "--ignore-patterns", "*.log", "-m", f"from {git_commit()}",
               check=False)
        wanted = int(before.get("current_version_number", 0)) + 1
    print(r.stdout + r.stderr, flush=True)
    if r.returncode != 0:
        sys.exit(f"the upload of {ref} failed")
    for _ in range(wait_minutes * 2):
        s = status(ref) or {}
        if str(s.get("status", "")).lower() == "ready" and int(s.get("current_version_number", 0)) >= wanted:
            print(f"{ref} version {wanted} is ready, {time.time() - t0:.0f} s after the upload started", flush=True)
            return
        print(f"{ref}: {s} (waiting for version {wanted})", flush=True)
        time.sleep(30)
    sys.exit(f"{ref} version {wanted} was not ready after {wait_minutes} min; check `kaggle datasets status {ref}`")


def poll_kernel_status(
    ref: str,
    *,
    wait_minutes: int = 120,
    queued_alert_seconds: int = DEFAULT_QUEUED_ALERT_SECONDS,
    poll_interval_seconds: int = DEFAULT_POLL_INTERVAL_SECONDS,
    max_transient_errors: int = 5,
    auth_refresh_fn=None,
    clock=time.monotonic,
    sleep_fn=time.sleep,
    reusable_notebook: bool = False,
) -> str:
    """Poll `kaggle kernels status <ref>` until completion/error/cancel, escalating if continuously QUEUED.

    - Tracks continuous time spent in `QUEUED`; once elapsed strictly exceeds `queued_alert_seconds`
      (default 480s / 8 min; set 0 to disable), exits non-zero with a structured `[QUEUED-STUCK-ALERT]`.
      When `reusable_notebook=True` (i.e. `--notebook-variant` is set), never suggests `kaggle kernels delete`
      (which removes the entire notebook) and directs recovery through Kaggle UI -> Active Events instead.
    - Resilient to transient API/network failures (retries up to `max_transient_errors` consecutive
      non-zero responses with backoff, resetting on any clean status poll).
    - Resilient to mid-poll 3-hour OAuth token expiry: on an auth error, attempts a single
      `check_kaggle_auth(force_refresh=True)` rollover and retries before failing fast.
    """
    if queued_alert_seconds < 0:
        sys.exit(f"--queued-alert-seconds must be >= 0, got {queued_alert_seconds}")
    interval = max(1, int(poll_interval_seconds))
    max_polls = max(1, int((wait_minutes * 60) // interval))
    refresh_fn = auth_refresh_fn or (lambda: check_kaggle_auth(force_refresh=True))
    queued_since: float | None = None
    consecutive_errors = 0
    auth_refreshed_since_ok = False
    last_state = ""
    for _ in range(max_polls):
        r = _sh_call("kaggle", "kernels", "status", ref, check=False, timeout=30)
        if r.returncode != 0:
            detail = (r.stdout + r.stderr).strip() or f"exit code {r.returncode}"
            if _AUTH_ERROR_RE.search(detail):
                if not auth_refreshed_since_ok:
                    auth_refreshed_since_ok = True
                    print(
                        f"[kaggle-auth] Mid-poll auth error on {ref} ({detail}); attempting OAuth refresh and retry...",
                        file=sys.stderr,
                        flush=True,
                    )
                    try:
                        refresh_fn()
                    except (Exception, SystemExit) as exc:
                        sys.exit(
                            f"Kaggle kernel status poll failed due to auth error ({detail}) and OAuth refresh failed ({exc}). "
                            "Run `kaggle auth login --force` to re-authenticate."
                        )
                    continue
                sys.exit(
                    f"Kaggle kernel status poll failed due to auth error after refresh ({detail}). "
                    "Run `kaggle auth login --force` to re-authenticate."
                )
            consecutive_errors += 1
            if consecutive_errors > int(max_transient_errors):
                sys.exit(
                    f"Kaggle kernel status poll for {ref} failed {consecutive_errors} consecutive times "
                    f"(last error: {detail})."
                )
            backoff = min(interval * consecutive_errors, 300)
            print(
                f"[kaggle-poll] Transient status error {consecutive_errors}/{max_transient_errors} "
                f"for {ref} ({detail}); retrying in {backoff}s...",
                file=sys.stderr,
                flush=True,
            )
            sleep_fn(backoff)
            continue

        consecutive_errors = 0
        auth_refreshed_since_ok = False
        state = r.stdout.strip()
        last_state = state
        print(state, flush=True)
        low = state.lower()
        if re.search(r"complete|error|cancel", low):
            return state
        if re.search(r"\bqueued\b", low):
            now_t = float(clock())
            if queued_since is None:
                queued_since = now_t
            queued_elapsed = now_t - queued_since
            if queued_alert_seconds > 0 and queued_elapsed > float(queued_alert_seconds):
                if reusable_notebook:
                    action_text = (
                        f"Do not delete reusable notebook {ref} (deletion removes all versions) and do not push a "
                        f"new version while this run is still queued/running. Stop the wedged run in Kaggle UI -> "
                        f"Active Events before retrying."
                    )
                    summary_text = (
                        f"Kaggle batch queue appears wedged on reusable notebook {ref}: do not delete the notebook "
                        f"and do not push another version until you stop the stuck run in Kaggle UI -> Active Events."
                    )
                else:
                    action_text = (
                        f"Do not blindly push v+1 over a wedged v1 when another GPU session may be active "
                        f"(that can leave an orphaned batch GPU session). Only if {ref} is an unsubmitted fresh v1, "
                        f"you can remove the whole notebook with `kaggle kernels delete {ref} -y` and push to an "
                        f"existing reusable slug via --notebook-variant; otherwise stop the wedged run in Kaggle UI -> Active Events."
                    )
                    summary_text = (
                        f"Kaggle batch queue appears wedged: do not blindly push v+1 over a wedged v1; "
                        f"check Kaggle UI -> Active Events, delete an unsubmitted fresh v1 with "
                        f"`kaggle kernels delete {ref} -y`, or push to an existing reusable slug via --notebook-variant."
                    )
                alert_payload = {
                    "alert": "QUEUED-STUCK-ALERT",
                    "kernel_ref": ref,
                    "reusable_notebook": bool(reusable_notebook),
                    "status": state,
                    "queued_seconds": round(queued_elapsed, 1),
                    "threshold_seconds": int(queued_alert_seconds),
                    "action": action_text,
                }
                msg = (
                    f"[QUEUED-STUCK-ALERT] {ref} has been continuously QUEUED for "
                    f"{queued_elapsed:.0f}s (>{queued_alert_seconds}s threshold). "
                    f"{summary_text} Details: {json.dumps(alert_payload, sort_keys=True)}"
                )
                sys.exit(msg)
        else:
            queued_since = None
        sleep_fn(interval)
    return last_state


def push_notebook(wait_minutes: int, weights: str | None = None, shuffle_seed: int | None = None, share=None,
                  gpu: bool = False, np_scores_dataset: str | None = None,
                  stack_options: dict | None = None, commit_smoke_n: int | None = None, probe: str | None = None,
                  *, check_auth: bool | None = None, queued_alert_seconds: int = DEFAULT_QUEUED_ALERT_SECONDS,
                  ranker_variant: str | None = None, notebook_variant: str | None = None) -> None:
    """Push pipeline/deploy/notebook.py as a one-cell private notebook, wait for its run, download its output.
    `gpu=True` sets `enable_gpu: true` in kernel-metadata.json (e.g., Kaggle T4x2); default False leaves CPU behavior
    unchanged. `np_scores_dataset` optionally attaches a Kaggle dataset holding precomputed np_scores.parquet.
    `stack_options` optionally patches Wave 1 GLACIER routing and library-mode constants in notebook.py.
    `commit_smoke_n` optionally sets COMMIT_SMOKE_N for fast commit smoke runs while keeping hidden reruns full.
    `queued_alert_seconds` escalates with `[QUEUED-STUCK-ALERT]` if continuous QUEUED time exceeds the threshold."""
    should_check = check_auth if check_auth is not None else (not _AUTH_VERIFIED_IN_MAIN and sh is _DEFAULT_SH)
    if should_check:
        check_kaggle_auth()
    w = notebook_set(weights)
    active_stack = validate_stack_options(stack_options, w)
    smoke_n = commit_smoke_value(commit_smoke_n)
    user = kaggle_user()
    ref = f"{user}/{NOTEBOOK_SLUG}"
    NOTEBOOK.mkdir(parents=True, exist_ok=True)
    source = notebook_source(weights, None if shuffle_seed is None else int(shuffle_seed), share_value(None if share is None else str(share)),
                             stack_options=active_stack or None, commit_smoke_n=smoke_n, probe=probe)
    sources = [f"{user}/{DATASETS[name]}" for name in attached(w)]
    if (
        ranker_variant
        or "e180_exclude_keys" in active_stack
        or "extra_reference_parquet" in active_stack
        or "subformula_ranker_file" in active_stack
        or "extlib_gapfill_parquet" in active_stack
        or "deep_reach_multicond_specialist_dir" in active_stack
        or "deep_reach_bayes_allocator_file" in active_stack
        or any(k in active_stack for k in ANACROSS_FILE_OPTIONS)
        or "c3_placer_config" in active_stack
        or "idf_modcos_tables" in active_stack
        or "dreams_ana_config" in active_stack
        or "fiora_v2_checkpoint" in active_stack
        or "fiora_g3_checkpoint" in active_stack
        or "extra_forward_spec" in active_stack
    ):
        ranker_ref = f"{user}/{DATASETS['ranker']}"
        if ranker_ref not in sources:
            sources.append(ranker_ref)
    if ranker_variant:
        print(
            f"[ranker-reuse] Attaching static ranker dataset {user}/{DATASETS['ranker']} "
            f"(fast path: 0 GB model re-upload via --ranker-variant {ranker_variant!r})",
            flush=True,
        )
    if notebook_variant:
        print(
            f"[notebook-reuse] Pushing to reusable notebook slug {ref} "
            f"(via --notebook-variant {notebook_variant!r}; ensure no version is running and pass -v N when submitting)",
            flush=True,
        )
    if np_scores_dataset:
        extra_ref = np_scores_dataset if "/" in np_scores_dataset else f"{user}/{np_scores_dataset}"
        if extra_ref not in sources:
            sources.append(extra_ref)
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 4}
    (NOTEBOOK / "notebook.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
    meta = {"id": ref, "title": NOTEBOOK_SLUG, "code_file": "notebook.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": bool(gpu), "enable_tpu": False, "enable_internet": False, "dataset_sources": sources,
            "competition_sources": [COMPETITION], "kernel_sources": [], "model_sources": []}
    (NOTEBOOK / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    r = sh("kaggle", "kernels", "push", "-p", str(NOTEBOOK), check=False)
    push_out = r.stdout + r.stderr
    print(push_out, flush=True)
    if r.returncode != 0 or "Kernel push error:" in push_out:
        sys.exit(f"the push of {ref} failed: {push_out.strip()}")
    poll_kernel_status(
        ref,
        wait_minutes=wait_minutes,
        queued_alert_seconds=queued_alert_seconds,
        reusable_notebook=bool(notebook_variant),
    )
    out = NOTEBOOK / "output"
    out.mkdir(exist_ok=True)
    r = sh("kaggle", "kernels", "output", ref, "-p", str(out), "--force", check=False)
    print(r.stdout + r.stderr + f"output in {out}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("what", choices=[*sorted(DATASETS), "notebook", "prepare"])
    ap.add_argument("--wait-minutes", type=int, default=120, help="how long to wait for Kaggle (default %(default)s)")
    ap.add_argument("--queued-alert-seconds", type=int, default=DEFAULT_QUEUED_ALERT_SECONDS,
                    help="notebook: escalate with [QUEUED-STUCK-ALERT] and non-zero exit if continuous QUEUED exceeds this many seconds (default %(default)s = 8 min; 0 disables)")
    ap.add_argument("--embedding-library", default=None, help="embedding: the embeddings file's directory (default the shared inputs' build/isomer_rank/embedding_library)")
    ap.add_argument("--obtainable", default=None, help=f"obtainable and prepare: npobt's table of keys (default the built inputs' {OBTAINABLE_TABLE}, else this checkout's)")
    ap.add_argument("--weights", default=None, help="notebook: the ranking stage's set of weights, a shipped set's name or shipped sets joined by '+' "
                    "(default: its shipped default, weights.py's DEFAULT); ranker and prepare: also ship the further checkpoints the set names "
                    "(ranker_files; default: the default set's)")
    ap.add_argument("--shuffle-seed", type=int, default=None, help="notebook: a probe, each molecule's guesses in a seeded random order")
    ap.add_argument("--probe", choices=PROBES, default=None, help="notebook: a probe, not a ranking (pipeline/submission.py PROBES): first-only keeps each molecule's "
                    "first guess and fills the other places with structures no test molecule can be; tail-shuffle keeps it and puts the other "
                    "guesses in a seeded random order; window-A-B writes the ranked candidates at places A to B in a seeded random order; "
                    "bottom-40-spectral and heavy-half keep full top-25 on their named test subsets and filler elsewhere; "
                    "zero-prior-rerank pins promoted rows and sorts !promoted DB rows by -(score - prior); "
                    "preshortlist-rescues-only enables shortlist_zero_prior_probe, drops S_base, and ranks R_new by -(score - prior) "
                    "(tail-shuffle/window-* require --shuffle-seed; all other probes refuse --shuffle-seed)")
    ap.add_argument("--variant", default=None, help="the code and ranker datasets and the notebook under names of their own, <name>-VARIANT")
    ap.add_argument("--staging-dir", default=None, help="optional directory for build/kaggle/{code,ranker,notebook,obtainable} staging (enables safe parallel --variant uploads)")
    ap.add_argument("--ranker-variant", default=None, help="notebook: fast-path reuse of an existing static model/ranker dataset (mass-spec-ranker-RANKER_VARIANT) "
                    "in place of this variant's own — works cleanly alongside --profile so code/profile-only changes upload 0 GB of models")
    ap.add_argument("--notebook-variant", default=None, help="notebook: push to a reusable notebook slug (mass-spec-pipeline-submit-NOTEBOOK_VARIANT, e.g. 'main' or 'probes') "
                    "while keeping --variant on code/ranker datasets (avoids brand-new v1 GPU queue wedges; never push while a version of that notebook is running, and pass -v N when submitting)")
    ap.add_argument("--ranker-dir", default=None, help="ranker and prepare: the directory of the installed checkpoints and their records (default the shared "
                    "inputs' build/isomer_rank/ranker); a branch that installed a checkpoint of its own names its build/isomer_rank/ranker")
    ap.add_argument("--share", default=None, help=f"notebook: the ranking stage's PubChem-only class share, a number strictly between 0 and 1, or "
                    f"{SHARE_LIMIT} (its limit at 0); default the shipped one, one third")
    ap.add_argument("--gpu", action="store_true", help="notebook: enable Kaggle GPU accelerator (e.g., T4x2) in kernel-metadata.json (off by default)")
    ap.add_argument("--np-scores", default=None, help="ranker and prepare: optional precomputed np_scores.parquet sidecar copied into build/kaggle/ranker/")
    ap.add_argument("--np-scores-dataset", default=None, help="notebook: optional Kaggle dataset slug (or user/slug) holding precomputed np_scores.parquet to attach")
    ap.add_argument("--index-np-score-file", default=None, help="ranker and prepare: optional precomputed row-aligned index_np_score.npy (and companion .record.json) copied into build/kaggle/ranker/")
    ap.add_argument("--commit-smoke-n", type=int, default=None, help="notebook: optional commit-run smoke cap N (0 writes schema-checked placeholder CSV after config validation, N>=1 runs N stratified molecules when KAGGLE_IS_COMPETITION_RERUN is unset/false; full test set on rerun)")
    ap.add_argument("--glacier-pos-file", default=None, help=f"ranker and prepare: optional positive GLACIER checkpoint PATH[:DEST_NAME] (default dest {DEFAULT_GLACIER_POS_NAME})")
    ap.add_argument("--glacier-neg-file", default=None, help=f"ranker and prepare: optional negative GLACIER checkpoint PATH[:DEST_NAME] (default dest {DEFAULT_GLACIER_NEG_NAME})")
    ap.add_argument("--e180-exclude-keys-file", default=None, help=f"ranker and prepare: optional e180-only key list PATH[:DEST_NAME] (default dest {DEFAULT_E180_KEYS_NAME})")
    ap.add_argument("--flare-file", default=None, help=f"ranker and prepare: optional FLARE checkpoint PATH[:DEST_NAME] (default dest {DEFAULT_FLARE_NAME})")
    ap.add_argument("--flare-v2-file", default=None, help=f"ranker and prepare: optional FLARE v2 checkpoint PATH[:DEST_NAME] (default dest {DEFAULT_FLARE_V2_NAME})")
    ap.add_argument("--spectral-combiner-v2-file", default=None, help=f"ranker and prepare: optional Wave D combiner_v2.json PATH[:DEST_NAME] (default dest {DEFAULT_COMBINER_V2_NAME})")
    ap.add_argument("--aprior-model-file", default=None, help=f"ranker and prepare: optional APRIOR JSON/.json.gz model PATH[:DEST_NAME] (default dest {DEFAULT_APRIOR_NAME})")
    ap.add_argument("--iceberg-file", default=None, help=f"ranker and prepare: optional ICEBERG checkpoint PATH[:DEST_NAME] (default dest {DEFAULT_ICEBERG_NAME})")
    ap.add_argument("--meta-reranker-file", default=None, help=f"ranker and prepare: optional Level-2 meta_reranker.json PATH[:DEST_NAME] (default dest {DEFAULT_META_RERANKER_NAME})")
    ap.add_argument("--deep-reach-mmp-lib-file", default=None, help=f"ranker and prepare: optional COCONUT MMP library JSON PATH[:DEST_NAME] (default dest {DEFAULT_DEEP_REACH_MMP_LIB_NAME})")
    ap.add_argument("--deep-reach-specialist-dir", default=None, help="ranker and prepare: optional LocalIsomerSpecialist directory (bundles monotone_logistic.json, monotone_hgbr.joblib, specialist.record.json, and monotone_hgbr.json when present)")
    ap.add_argument("--extra-reference-parquet-file", default=None, help=f"ranker and prepare: optional extra reference parquet overlay PATH[:DEST_NAME] (default dest {DEFAULT_EXTRA_REFERENCE_PARQUET_NAME})")
    ap.add_argument("--extra-ranker-file", action="append", default=None, help="ranker and prepare: optional extra ranker checkpoint PATH[:DEST_NAME] (repeatable, e.g. last.pt:ranker_v2_clean.pt)")
    ap.add_argument("--omit-legacy-glacier", action="store_true", help="ranker and prepare: omit glacier_msg.ckpt when both --glacier-pos-file and --glacier-neg-file are bundled")
    # Declarative `--profile <name>` + repeatable `--set KEY=VALUE` derived directly from pipeline/config.py
    CFG.add_profile_args(ap)
    return ap


def main() -> None:
    ap = build_arg_parser()
    a = ap.parse_args()
    share_value(a.share)  # refused before anything is pushed
    commit_smoke_value(a.commit_smoke_n)  # refused before anything is pushed
    probe_value(a.probe, a.shuffle_seed)  # refused before anything is pushed
    if a.what != "notebook" and (a.probe is not None or a.ranker_variant is not None or a.notebook_variant is not None):
        sys.exit(
            "--probe, --ranker-variant, and --notebook-variant go with `notebook` only "
            "(fast path for code/profile-only changes: upload `code --variant V`, then push "
            "`notebook --variant V --ranker-variant EXISTING_RANKER_V --notebook-variant main --profile PROFILE`)"
        )
    if a.queued_alert_seconds < 0:
        sys.exit(f"--queued-alert-seconds must be >= 0, got {a.queued_alert_seconds}")
    if a.probe is not None and not a.variant:
        sys.exit("--probe needs --variant NAME: a probe goes to a notebook of its own, never to a version of a scored pipeline's notebook")
    if a.what == "notebook":
        eff_nb_variant = a.notebook_variant if a.notebook_variant is not None else a.variant
        eff_flag = "--notebook-variant" if a.notebook_variant is not None else "--variant"
        if a.probe is not None and eff_nb_variant is not None and "probe" not in eff_nb_variant:
            sys.exit(
                f"--probe cannot target {eff_flag} {eff_nb_variant!r}: "
                "use a dedicated probe notebook slug containing 'probe' (e.g. --notebook-variant probes)"
            )
        if a.probe is None and eff_nb_variant is not None and "probe" in eff_nb_variant:
            sys.exit(
                f"a scored notebook run (without --probe) cannot target {eff_flag} {eff_nb_variant!r}: "
                "reserve notebook slugs containing 'probe' for `--probe` runs (use e.g. --notebook-variant main)"
            )
    try:
        pcfg = CFG.PipelineConfig.from_args(a, kaggle_mode=True)
        eff_weights = pcfg.weights
        stack_opts = pcfg.to_stack_options(weights_block=notebook_set(eff_weights) if a.what == "notebook" else None)
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(str(exc))
    if stack_opts.get("shortlist_zero_prior_probe") and a.probe != "preshortlist-rescues-only":
        sys.exit("--set shortlist_zero_prior_probe=true requires --probe preshortlist-rescues-only and --variant NAME")
    use_variant(a.variant, a.ranker_variant, a.notebook_variant)
    if a.staging_dir:
        apply_staging_dir(a.staging_dir)
    if a.ranker_dir:
        global RANKER
        RANKER = Path(a.ranker_dir).resolve()
    ranker_kw = {}
    if a.glacier_pos_file is not None:
        ranker_kw["glacier_pos_file"] = a.glacier_pos_file
    if a.glacier_neg_file is not None:
        ranker_kw["glacier_neg_file"] = a.glacier_neg_file
    if a.e180_exclude_keys_file is not None:
        ranker_kw["e180_exclude_keys_file"] = a.e180_exclude_keys_file
    if a.flare_file is not None:
        ranker_kw["flare_file"] = a.flare_file
    if a.flare_v2_file is not None:
        ranker_kw["flare_v2_file"] = a.flare_v2_file
    if a.spectral_combiner_v2_file is not None:
        ranker_kw["spectral_combiner_v2_file"] = a.spectral_combiner_v2_file
    if a.aprior_model_file is not None:
        ranker_kw["aprior_model_file"] = a.aprior_model_file
    if a.iceberg_file is not None:
        ranker_kw["iceberg_file"] = a.iceberg_file
    if a.meta_reranker_file is not None:
        ranker_kw["meta_reranker_file"] = a.meta_reranker_file
    if a.deep_reach_mmp_lib_file is not None:
        ranker_kw["deep_reach_mmp_lib_file"] = a.deep_reach_mmp_lib_file
    if a.deep_reach_specialist_dir is not None:
        ranker_kw["deep_reach_specialist_dir"] = a.deep_reach_specialist_dir
    if a.extra_reference_parquet_file is not None:
        ranker_kw["extra_reference_parquet_file"] = a.extra_reference_parquet_file
    if a.what in ("ranker", "prepare") and (a.profile is not None or getattr(a, "set_overrides", None)):
        local_pcfg = CFG.PipelineConfig.from_args(a, kaggle_mode=False)
        for kw_name, attr_name, def_name in (
            ("glacier_pos_file", "glacier_pos_checkpoint", DEFAULT_GLACIER_POS_NAME),
            ("glacier_neg_file", "glacier_neg_checkpoint", DEFAULT_GLACIER_NEG_NAME),
            ("e180_exclude_keys_file", "e180_exclude_keys", DEFAULT_E180_KEYS_NAME),
            ("flare_file", "flare_checkpoint", DEFAULT_FLARE_NAME),
            ("flare_v2_file", "flare_v2_checkpoint", DEFAULT_FLARE_V2_NAME),
            ("spectral_combiner_v2_file", "spectral_combiner_v2", DEFAULT_COMBINER_V2_NAME),
            ("aprior_model_file", "aprior_model", DEFAULT_APRIOR_NAME),
            ("iceberg_file", "iceberg_checkpoint", DEFAULT_ICEBERG_NAME),
            ("meta_reranker_file", "meta_reranker", DEFAULT_META_RERANKER_NAME),
            ("deep_reach_mmp_lib_file", "deep_reach_mmp_lib", DEFAULT_DEEP_REACH_MMP_LIB_NAME),
            ("deep_reach_predicted_parent_store_file", "deep_reach_predicted_parent_store", DEFAULT_DEEP_REACH_PREDICTED_PARENT_STORE_NAME),
            ("extra_reference_parquet_file", "extra_reference_parquet", DEFAULT_EXTRA_REFERENCE_PARQUET_NAME),
            ("subformula_ranker_file", "subformula_ranker_file", DEFAULT_SUBFORMULA_RANKER_NAME),
            ("extlib_gapfill_parquet_file", "extlib_gapfill_parquet", DEFAULT_EXTLIB_GAPFILL_PARQUET_NAME),
            ("deep_reach_bayes_allocator_file", "deep_reach_bayes_allocator_file", DEFAULT_DEEP_REACH_BAYES_ALLOCATOR_NAME),
        ):
            val = getattr(local_pcfg, attr_name, None)
            if kw_name not in ranker_kw and val and Path(val).is_file():
                p_val = Path(val)
                ranker_kw[kw_name] = str(val) if p_val.name == def_name else f"{p_val}:{p_val.name}"
        if "deep_reach_specialist_dir" not in ranker_kw and local_pcfg.deep_reach_specialist_dir and Path(local_pcfg.deep_reach_specialist_dir).is_dir():
            ranker_kw["deep_reach_specialist_dir"] = local_pcfg.deep_reach_specialist_dir
        if "deep_reach_shift_specialist_dir" not in ranker_kw and local_pcfg.deep_reach_shift_specialist_dir and Path(local_pcfg.deep_reach_shift_specialist_dir).is_dir():
            ranker_kw["deep_reach_shift_specialist_dir"] = local_pcfg.deep_reach_shift_specialist_dir
        if "deep_reach_multicond_specialist_dir" not in ranker_kw and local_pcfg.deep_reach_multicond_specialist_dir and Path(local_pcfg.deep_reach_multicond_specialist_dir).is_dir():
            ranker_kw["deep_reach_multicond_specialist_dir"] = local_pcfg.deep_reach_multicond_specialist_dir
        if "anacross_files" not in ranker_kw:
            an = (
                anacross_bundle_files(local_pcfg)
                + c3_placer_bundle_files(local_pcfg)
                + idf_modcos_bundle_files(local_pcfg)
                + dreams_ana_bundle_files(local_pcfg)
                + fiora_v2_bundle_files(local_pcfg)
                + fiora_g3_bundle_files(local_pcfg)
                + extra_forward_bundle_files(local_pcfg)
                + mass_vnp_bundle_files(local_pcfg)
            )
            if an:
                ranker_kw["anacross_files"] = an
        if "w13c1_extra_checkpoints" not in ranker_kw and local_pcfg.w13c1_extra_checkpoints:
            extra_valid = [str(p) for p in local_pcfg.w13c1_extra_checkpoints if Path(p).is_file()]
            if extra_valid:
                ranker_kw["w13c1_extra_checkpoints"] = extra_valid
    if a.extra_ranker_files if hasattr(a, "extra_ranker_files") else a.extra_ranker_file:
        ranker_kw["extra_ranker_files"] = a.extra_ranker_file
    if a.omit_legacy_glacier:
        ranker_kw["omit_legacy_glacier"] = True
    if a.index_np_score_file is not None:
        ranker_kw["index_np_score_file"] = a.index_np_score_file
    if a.what == "prepare":
        extra = f"{obtainable_dir(a.obtainable)}\n" if notebook_set(eff_weights).get("npobt") else ""
        print(f"{code_dir()}\n{ranker_dir(eff_weights, np_scores=a.np_scores, **ranker_kw)}\n{extra}nothing uploaded")
    elif a.what == "notebook":
        nb_kw = {}
        if stack_opts:
            nb_kw["stack_options"] = stack_opts
        if a.commit_smoke_n is not None:
            nb_kw["commit_smoke_n"] = a.commit_smoke_n
        if a.probe is not None:
            nb_kw["probe"] = a.probe
        if a.queued_alert_seconds != DEFAULT_QUEUED_ALERT_SECONDS:
            nb_kw["queued_alert_seconds"] = a.queued_alert_seconds
        if a.ranker_variant is not None:
            nb_kw["ranker_variant"] = a.ranker_variant
        if a.notebook_variant is not None:
            nb_kw["notebook_variant"] = a.notebook_variant
        push_notebook(
            a.wait_minutes,
            eff_weights,
            a.shuffle_seed,
            a.share,
            gpu=a.gpu,
            np_scores_dataset=a.np_scores_dataset,
            **nb_kw,
        )
    else:
        global _AUTH_VERIFIED_IN_MAIN
        check_kaggle_auth()
        _AUTH_VERIFIED_IN_MAIN = True
        try:
            upload(a.what, {"index": index_dir, "reference": reference_dir, "code": code_dir,
                            "ranker": lambda: ranker_dir(eff_weights, np_scores=a.np_scores, **ranker_kw), "analogue": analogue_dir,
                            "embedding": lambda: embedding_dir(a.embedding_library), "obtainable": lambda: obtainable_dir(a.obtainable)}[a.what](),
                   a.wait_minutes)
        finally:
            _AUTH_VERIFIED_IN_MAIN = False


if __name__ == "__main__":
    main()
