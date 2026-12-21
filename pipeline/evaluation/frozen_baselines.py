"""Frozen read-only baseline `ranked_dirs` snapshot builder, verifier, and resolver (`frozen_baselines/v1`).

Eliminates redundant champion baseline `stage.run()` recomputation across parallel swarm branches by
storing SHA-256-sealed, optionally read-only baseline `ranked.parquet` + `molecules.parquet` snapshots
under one canonical layout:

    <root>/<profile>/<dataset>/<mode>/ranked.parquet
    <root>/<profile>/<dataset>/<mode>/molecules.parquet
    <root>/<profile>/manifest.json

STRICT CASMI LOCK:
  - `build-from-cube` refuses any CASMI dataset unconditionally (`PermissionError`).
  - `register-live`, `resolve_baseline_dirs`, and `verify_snapshot` fail closed with `PermissionError`
    on any CASMI dataset (by name or `is_casmi=True` manifest flag) unless BOTH `casmi_locked=True`
    AND a verified `reviewer_pass_record` file containing an explicit `PASS` verdict are supplied
    (delegating directly to `pipeline.evaluation.judge.enforce_casmi_guard`).

Subcommands:
  build-from-cube  Materialize exact bit-for-bit verified dev04 baseline dirs from `build/dev04_cube`
  register-live    Atomically copy & register a live `stage.run()` output dir into the canonical layout
  verify           Verify manifest schema, CASMI locks, file presence, and SHA-256 integrity
  resolve          Resolve verified `(dataset, mode) -> Path` entries as JSON

Zero imports from `pipeline.results.*` or `legacy-pipeline` — safe for offline Kaggle `code.zip`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.paths import FROZEN_BASELINES, INPUTS, OUT  # noqa: E402

SCHEMA_VERSION = "frozen_baselines/v1"
DEFAULT_SHARED_ROOT = FROZEN_BASELINES
DEFAULT_OUT_ROOT = OUT / "frozen_baselines"
VALID_MODES: tuple[str, ...] = ("noref", "twins", "nolib")
DEV_DATASETS: tuple[str, ...] = DC.DEV_DATASETS
CASMI_DATASETS: tuple[str, ...] = ("casmi2022_transfer", "casmi2017")
REQUIRED_RANKED_COLS: frozenset[str] = frozenset({"molecule_id", "key", "rank"})
REQUIRED_MOLECULES_COLS: frozenset[str] = frozenset({"molecule_id"})


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _is_casmi(name: str) -> bool:
    return "casmi" in str(name).lower()


_RECORD_CASMI_FIELDS: tuple[str, ...] = (
    "input",
    "inputs",
    "dataset",
    "datasets",
    "output",
    "outputs",
    "spectra",
    "candidates",
    "source_dir",
    "registered_from",
)


def _obj_mentions_casmi(obj: Any) -> bool:
    if isinstance(obj, str):
        return _is_casmi(obj)
    if isinstance(obj, Mapping):
        return any(_obj_mentions_casmi(v) for v in obj.values())
    if isinstance(obj, (list, tuple, set)):
        return any(_obj_mentions_casmi(v) for v in obj)
    return False


def _record_json_mentions_casmi(record_path: Path) -> bool:
    """Return True if a live stage `record.json`'s input/dataset/output provenance references CASMI."""
    if not record_path.is_file():
        return False
    raw = record_path.read_text(encoding="utf-8", errors="replace")
    try:
        data = json.loads(raw)
    except Exception:
        return _is_casmi(raw)
    if not isinstance(data, Mapping):
        return _is_casmi(raw)
    return any(_obj_mentions_casmi(data[k]) for k in _RECORD_CASMI_FIELDS if k in data)


def _profile_sha256(profile: str, fallback_spec: Mapping[str, Any] | None = None) -> str:
    prof_path = ROOT / "pipeline" / "profiles" / f"{profile}.json"
    if prof_path.is_file():
        return DC.file_sha256(prof_path)
    payload = json.dumps(fallback_spec if fallback_spec is not None else {"profile": profile}, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_mode(mode: str) -> str:
    m = str(mode).strip()
    if m not in VALID_MODES:
        raise ValueError(f"unsupported mode {mode!r}; expected one of {VALID_MODES}")
    return m


def _validate_modes(modes: Sequence[str]) -> list[str]:
    if not modes:
        raise ValueError("modes must not be empty")
    out: list[str] = []
    for m in modes:
        vm = _validate_mode(m)
        if vm not in out:
            out.append(vm)
    return out


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), prefix=f".{dst.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        shutil.copyfile(src, tmp)
        with tmp.open("rb") as fh:
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def set_tree_read_only(directory: Path) -> None:
    """Remove write bits (`chmod a-w`) from every non-symlink file and directory under `directory` bottom-up."""
    root_d = Path(directory).resolve()
    if not root_d.exists():
        raise FileNotFoundError(f"cannot freeze missing directory: {root_d}")
    files: list[Path] = []
    dirs: list[Path] = []
    for p in root_d.rglob("*"):
        if p.is_symlink():
            continue
        if p.is_dir():
            dirs.append(p)
        else:
            files.append(p)
    for f in files:
        f.chmod(f.stat().st_mode & ~0o222)
    for d in sorted(dirs, key=lambda x: len(x.parts), reverse=True):
        d.chmod(d.stat().st_mode & ~0o222)
    root_d.chmod(root_d.stat().st_mode & ~0o222)


def _check_writable_profile_dir(profile_dir: Path) -> None:
    if profile_dir.exists() and not os.access(profile_dir, os.W_OK):
        raise PermissionError(
            f"snapshot directory is read-only: {profile_dir} "
            "(choose a new --out directory, or explicitly unlock permissions before rebuilding)"
        )
    mf = profile_dir / "manifest.json"
    if mf.exists() and not os.access(mf, os.W_OK):
        raise PermissionError(f"snapshot manifest is read-only: {mf}")


def resolve_baselines_root(root: str | Path | None = None, *, profile: str | None = None) -> Path:
    """Resolve the frozen baselines root: explicit arg -> worktree `OUT/frozen_baselines` -> shared `INPUTS/frozen_baselines`."""
    if root is not None:
        return Path(root).expanduser().resolve()
    if profile is not None:
        safe_p = DC._validate_safe_name(profile, kind="profile name")
        if (DEFAULT_OUT_ROOT / safe_p / "manifest.json").is_file():
            return DEFAULT_OUT_ROOT
        if (DEFAULT_SHARED_ROOT / safe_p / "manifest.json").is_file():
            return DEFAULT_SHARED_ROOT
    if DEFAULT_OUT_ROOT.is_dir() and not DEFAULT_SHARED_ROOT.is_dir():
        return DEFAULT_OUT_ROOT
    return DEFAULT_SHARED_ROOT


def _resolve_profile_dir(profile: str, root: str | Path | None = None) -> Path:
    safe_p = DC._validate_safe_name(profile, kind="profile name")
    base_root = resolve_baselines_root(root, profile=safe_p)
    return DC._check_within_dir(base_root, base_root / safe_p)


def _load_manifest(profile_dir: Path, expected_profile: str) -> dict[str, Any]:
    mf = profile_dir / "manifest.json"
    if not mf.is_file():
        raise FileNotFoundError(f"frozen baseline manifest not found: {mf}")
    data = json.loads(mf.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"corrupt frozen baseline manifest (expected JSON object): {mf}")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported frozen baseline schema_version {data.get('schema_version')!r} in {mf} (expected {SCHEMA_VERSION!r})"
        )
    if str(data.get("profile", "")) != expected_profile:
        raise ValueError(
            f"manifest profile mismatch in {mf}: manifest names {data.get('profile')!r}, expected {expected_profile!r}"
        )
    entries = data.get("entries")
    if not isinstance(entries, dict):
        raise ValueError(f"manifest missing 'entries' mapping: {mf}")
    return data


def _verify_entry_files(
    profile_dir: Path,
    entry: Mapping[str, Any],
    *,
    dataset: str | None = None,
    mode: str | None = None,
    verify_hashes: bool = True,
    casmi_locked: bool = False,
    reviewer_pass_record: Path | None = None,
) -> Path:
    rel_dir = str(entry.get("rel_dir", ""))
    if not rel_dir:
        raise ValueError(f"manifest entry missing rel_dir: {entry!r}")
    raw_entry_dir = profile_dir / rel_dir
    if raw_entry_dir.is_symlink():
        raise ValueError(f"frozen baseline directory must not be a symlink: {raw_entry_dir}")
    entry_dir = DC._check_within_dir(profile_dir, raw_entry_dir)
    if dataset is not None and mode is not None:
        expected_entry_dir = DC._check_within_dir(profile_dir, profile_dir / dataset / mode)
        if entry_dir != expected_entry_dir:
            raise ValueError(
                f"manifest rel_dir {rel_dir!r} for ({dataset!r}, {mode!r}) does not match canonical directory "
                f"{expected_entry_dir}"
            )
    if (
        bool(entry.get("is_casmi", False))
        or _is_casmi(rel_dir)
        or _is_casmi(str(entry_dir))
        or _is_casmi(str(entry.get("registered_from", "")))
    ):
        guard_name = dataset if (dataset and _is_casmi(dataset)) else f"casmi:{dataset or rel_dir}"
        J.enforce_casmi_guard(
            [guard_name],
            casmi_locked=bool(casmi_locked),
            reviewer_pass_record=reviewer_pass_record,
        )
    if not entry_dir.is_dir():
        raise FileNotFoundError(f"frozen baseline directory missing: {entry_dir}")
    files_meta = entry.get("files")
    if not isinstance(files_meta, dict):
        raise ValueError(f"manifest entry missing 'files' metadata: {entry!r}")
    for fname in ("ranked.parquet", "molecules.parquet"):
        finfo = files_meta.get(fname)
        if not isinstance(finfo, dict) or not finfo.get("sha256"):
            raise ValueError(f"manifest entry for {rel_dir!r} missing sha256 metadata for {fname!r}")
        raw_expected_fp = entry_dir / fname
        if raw_expected_fp.is_symlink():
            raise ValueError(f"frozen baseline file must not be a symlink: {raw_expected_fp}")
        expected_fp = DC._check_within_dir(profile_dir, raw_expected_fp)
        rel_path = str(finfo.get("rel_path") or f"{rel_dir}/{fname}")
        raw_fp = profile_dir / rel_path
        if raw_fp.is_symlink():
            raise ValueError(f"frozen baseline manifest rel_path must not be a symlink: {raw_fp}")
        fp = DC._check_within_dir(profile_dir, raw_fp)
        if fp != expected_fp:
            raise ValueError(
                f"manifest rel_path {rel_path!r} for {fname!r} does not match canonical file {expected_fp}"
            )
        if not fp.is_file():
            raise FileNotFoundError(f"frozen baseline file missing: {fp}")
        if verify_hashes:
            got = DC.file_sha256(fp)
            exp = str(finfo["sha256"])
            if got != exp:
                raise ValueError(
                    f"SHA-256 mismatch on frozen baseline {rel_path}: got {got}, expected {exp}"
                )
    return entry_dir


def _build_entry_metadata(
    profile_dir: Path,
    dataset: str,
    mode: str,
    source: str,
    ranked_path: Path,
    molecules_path: Path,
    *,
    is_casmi: bool | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    r_schema = set(pq.read_schema(ranked_path).names)
    m_schema = set(pq.read_schema(molecules_path).names)
    if not (REQUIRED_RANKED_COLS <= r_schema):
        raise ValueError(f"{ranked_path}: missing required ranked columns {sorted(REQUIRED_RANKED_COLS - r_schema)}")
    if not (REQUIRED_MOLECULES_COLS <= m_schema):
        raise ValueError(f"{molecules_path}: missing required molecules columns {sorted(REQUIRED_MOLECULES_COLS - m_schema)}")

    n_mol = int(pq.ParquetFile(molecules_path).metadata.num_rows)
    n_rows = int(pq.ParquetFile(ranked_path).metadata.num_rows)
    rel_dir = f"{dataset}/{mode}"
    entry: dict[str, Any] = {
        "dataset": dataset,
        "mode": mode,
        "source": source,
        "is_casmi": bool(_is_casmi(dataset) if is_casmi is None else (_is_casmi(dataset) or is_casmi)),
        "rel_dir": rel_dir,
        "n_molecules": n_mol,
        "n_ranked_rows": n_rows,
        "files": {
            "ranked.parquet": {
                "rel_path": f"{rel_dir}/ranked.parquet",
                "sha256": DC.file_sha256(ranked_path),
                "bytes": int(ranked_path.stat().st_size),
            },
            "molecules.parquet": {
                "rel_path": f"{rel_dir}/molecules.parquet",
                "sha256": DC.file_sha256(molecules_path),
                "bytes": int(molecules_path.stat().st_size),
            },
        },
    }
    if extra:
        entry.update(extra)
    return entry


def _manifest_source_label(entries: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> str:
    sources: set[str] = set()
    for modes_map in entries.values():
        if isinstance(modes_map, Mapping):
            for info in modes_map.values():
                if isinstance(info, Mapping) and info.get("source"):
                    sources.add(str(info["source"]))
    if len(sources) == 1:
        return next(iter(sources))
    if not sources:
        return "unknown"
    return "mixed"


def build_from_cube(
    profile: str = "wave_d_s4_t1a",
    out_root: str | Path | None = None,
    *,
    cube_dir: str | Path | None = None,
    modes: Sequence[str] = VALID_MODES,
    datasets: Sequence[str] | None = None,
    keep: int = 100,
    read_only: bool = False,
    log=print,
) -> dict[str, Any]:
    """Build exact bit-for-bit verified `dev04` frozen baseline `ranked_dirs` directly from `build/dev04_cube`.

    Verifies `max_rr_diff == 0.0` across every molecule and mode against the cube's sealed frozen baseline
    `baselines/<profile>.json` (or fresh `score_arrangement_on_cube` if not yet sealed in the cube).
    """
    safe_profile = DC._validate_safe_name(profile, kind="profile name")
    mode_list = _validate_modes(modes)
    if isinstance(keep, bool) or int(keep) < J.CUT:
        raise ValueError(f"keep must be an integer >= {J.CUT}, got {keep!r}")
    keep_i = int(keep)

    target_ds = list(DEV_DATASETS) if datasets is None else [str(d).strip() for d in datasets if str(d).strip()]
    if not target_ds:
        raise ValueError("datasets must not be empty")
    for d in target_ds:
        if _is_casmi(d):
            raise PermissionError(
                f"STRICT CASMI LOCK: build-from-cube refuses CASMI dataset {d!r}; "
                "use register-live with --casmi-locked and --reviewer-pass-record after pre-run PASS."
            )
    DC.assert_no_casmi(target_ds)

    base_out = DEFAULT_OUT_ROOT if out_root is None else Path(out_root).expanduser().resolve()
    profile_dir = DC._check_within_dir(base_out, base_out / safe_profile)
    DC._check_not_readonly_inputs(profile_dir)
    _check_writable_profile_dir(profile_dir)

    cdir = DC.resolve_cube_dir(cube_dir)
    manifest_raw = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))

    # Resolve arrangement spec (preferring sealed baselines/<profile>.json spec when available)
    ref_pm = J._load_frozen_baseline(cdir, manifest_raw, safe_profile)
    ref_source = f"cube:baselines/{safe_profile}.json"
    binfo = manifest_raw.get("baselines", {}).get(safe_profile)
    if binfo is not None:
        bmeta = json.loads((cdir / binfo["json"]).read_text(encoding="utf-8"))
        spec = dict(bmeta["spec"])
    else:
        spec = J.preset_arrangement(safe_profile, cube_dir=cdir)
        ref_source = "cube:score_arrangement_on_cube"

    want_chans = J.needed_channels_for_spec(spec)
    _, molecules, base, channels = DC.load_cube(cdir, channels=want_chans)

    log(f"[frozen_baselines] ranking {safe_profile!r} on dev04_cube ({len(target_ds)} datasets x {len(mode_list)} modes, keep={keep_i})...")
    calc_pm, ranked_tables = J.rank_arrangement_on_cube(
        molecules,
        base,
        channels,
        spec,
        tier="dev04",
        modes=mode_list,
        cube_dir=cdir,
        datasets=target_ds,
        keep=keep_i,
    )
    if ref_pm is None:
        ref_pm = calc_pm

    truth = J._load_truth_keys(target_ds, base=base)
    ref_idx = ref_pm.set_index(ref_pm["molecule_id"].astype(str))

    entries: dict[str, dict[str, Any]] = {}
    max_rr_diff = 0.0
    max_place_diff = 0.0
    n_checked = 0

    for ds in target_ds:
        entries[ds] = {}
        for mode in mode_list:
            if (ds, mode) not in ranked_tables:
                raise RuntimeError(f"missing ranked table for ({ds!r}, {mode!r})")
            ranked_df, mols_df = ranked_tables[(ds, mode)]
            dest_dir = DC._check_within_dir(profile_dir, profile_dir / ds / mode)
            dest_dir.mkdir(parents=True, exist_ok=True)
            rk_p = dest_dir / "ranked.parquet"
            mol_p = dest_dir / "molecules.parquet"
            DC._atomic_write_parquet(rk_p, ranked_df)
            DC._atomic_write_parquet(mol_p, mols_df)

            # Bit-for-bit verification via judge.score_ranked_dir against sealed cube baseline
            scored = J.score_ranked_dir(dest_dir, truth)
            mids = scored["molecule_id"].astype(str).tolist()
            ref_sub = ref_idx.reindex(mids)
            rr_got = np.nan_to_num(scored["rr"].to_numpy(np.float64), nan=0.0)
            rr_ref = np.nan_to_num(ref_sub[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
            pl_got = scored["place"].to_numpy(np.float64)
            pl_ref = ref_sub[f"place_{mode}"].to_numpy(np.float64)

            diff_rr = float(np.max(np.abs(rr_got - rr_ref))) if len(rr_got) else 0.0
            both_fin = np.isfinite(pl_got) & np.isfinite(pl_ref)
            xor_fin = np.isfinite(pl_got) != np.isfinite(pl_ref)
            diff_pl = (
                float("inf")
                if bool(xor_fin.any())
                else (float(np.max(np.abs(pl_got[both_fin] - pl_ref[both_fin]))) if bool(both_fin.any()) else 0.0)
            )
            max_rr_diff = max(max_rr_diff, diff_rr)
            max_place_diff = max(max_place_diff, diff_pl)
            n_checked += len(mids)

            if diff_rr > 0.0 or diff_pl > 0.0:
                raise RuntimeError(
                    f"frozen baseline parity verification failed on ({ds}, {mode}): "
                    f"max_rr_diff={diff_rr:.3e}, max_place_diff={diff_pl:.3e}"
                )

            entries[ds][mode] = _build_entry_metadata(
                profile_dir,
                ds,
                mode,
                "dev04_cube",
                rk_p,
                mol_p,
                extra={"verified_max_rr_diff": diff_rr, "keep": keep_i},
            )
            log(f"  wrote {ds}/{mode}: {len(mids):,} mols, {len(ranked_df):,} rows (max_rr_diff={diff_rr:.2e})")

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "profile": safe_profile,
        "profile_sha256": _profile_sha256(safe_profile, fallback_spec=spec),
        "git_commit": _git_commit(),
        "built_utc": _utc_now(),
        "source": "dev04_cube",
        "keep": keep_i,
        "cube_dir": str(cdir),
        "cube_manifest_sha256": DC.file_sha256(cdir / "manifest.json"),
        "verification": {
            "reference_source": ref_source,
            "max_rr_diff": max_rr_diff,
            "max_place_diff": max_place_diff,
            "n_molecule_mode_checks": n_checked,
            "exact_parity": bool(max_rr_diff == 0.0 and max_place_diff == 0.0),
        },
        "entries": entries,
    }
    DC._atomic_write_json(profile_dir / "manifest.json", manifest)

    if read_only:
        set_tree_read_only(profile_dir)
        log(f"[frozen_baselines] locked read-only: {profile_dir}")
    log(
        f"[frozen_baselines] built {profile_dir} (max_rr_diff={max_rr_diff:.2e}, "
        f"checks={n_checked:,}, read_only={bool(read_only)})"
    )
    return manifest


def register_live(
    profile: str,
    dataset: str,
    mode: str,
    src_dir: str | Path,
    out_root: str | Path | None = None,
    *,
    casmi_locked: bool = False,
    reviewer_pass_record: str | Path | None = None,
    read_only: bool = False,
    overwrite: bool = False,
    log=print,
) -> dict[str, Any]:
    """Atomically copy and register a verified live `stage.run()` output dir into the canonical snapshot layout.

    Enforces strict CASMI lock: CASMI datasets fail closed with `PermissionError` unless BOTH
    `casmi_locked=True` and a valid `reviewer_pass_record` with explicit `PASS` verdict are passed.
    """
    safe_profile = DC._validate_safe_name(profile, kind="profile name")
    safe_ds = DC._validate_safe_name(dataset, kind="dataset name")
    safe_mode = _validate_mode(mode)
    rec_path = Path(reviewer_pass_record) if reviewer_pass_record is not None else None
    src = Path(src_dir).expanduser().resolve()

    # Enforce strict CASMI lock on dataset name AND raw/resolved source directory BEFORE reading any file!
    is_casmi = _is_casmi(safe_ds) or _is_casmi(str(src_dir)) or _is_casmi(str(src))
    if is_casmi:
        guard_ds = safe_ds if _is_casmi(safe_ds) else f"casmi:{safe_ds}"
        J.enforce_casmi_guard([guard_ds], casmi_locked=bool(casmi_locked), reviewer_pass_record=rec_path)

    src_ranked = src / "ranked.parquet"
    src_mols = src / "molecules.parquet"
    if not src_ranked.is_file():
        raise FileNotFoundError(f"live ranked.parquet not found: {src_ranked}")
    if not src_mols.is_file():
        raise FileNotFoundError(f"live molecules.parquet not found: {src_mols}")

    # Also inspect resolved parquet targets and live stage `record.json` provenance BEFORE reading/copying parquets!
    if (
        not is_casmi
        and (
            _is_casmi(str(src_ranked.resolve()))
            or _is_casmi(str(src_mols.resolve()))
            or _record_json_mentions_casmi(src / "record.json")
        )
    ):
        is_casmi = True
        J.enforce_casmi_guard([f"casmi:{safe_ds}"], casmi_locked=bool(casmi_locked), reviewer_pass_record=rec_path)

    # Validate source schemas BEFORE creating/modifying output dirs
    r_cols = set(pq.read_schema(src_ranked).names)
    m_cols = set(pq.read_schema(src_mols).names)
    if not (REQUIRED_RANKED_COLS <= r_cols):
        raise ValueError(f"{src_ranked}: missing required columns {sorted(REQUIRED_RANKED_COLS - r_cols)}")
    if not (REQUIRED_MOLECULES_COLS <= m_cols):
        raise ValueError(f"{src_mols}: missing required columns {sorted(REQUIRED_MOLECULES_COLS - m_cols)}")

    base_out = DEFAULT_OUT_ROOT if out_root is None else Path(out_root).expanduser().resolve()
    profile_dir = DC._check_within_dir(base_out, base_out / safe_profile)
    DC._check_not_readonly_inputs(profile_dir)
    _check_writable_profile_dir(profile_dir)

    mf_path = profile_dir / "manifest.json"
    if mf_path.is_file():
        manifest = _load_manifest(profile_dir, safe_profile)
        entries = dict(manifest["entries"])
    else:
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "profile": safe_profile,
            "profile_sha256": _profile_sha256(safe_profile),
            "git_commit": _git_commit(),
            "built_utc": _utc_now(),
            "source": "live_stage_run",
            "entries": {},
        }
        entries = manifest["entries"]

    existing_ds = dict(entries.get(safe_ds, {}))
    if safe_mode in existing_ds and not overwrite:
        raise FileExistsError(
            f"frozen baseline entry ({safe_ds!r}, {safe_mode!r}) already exists in {profile_dir}; pass overwrite=True to replace"
        )

    dest_dir = DC._check_within_dir(profile_dir, profile_dir / safe_ds / safe_mode)
    if dest_dir.exists() and not os.access(dest_dir, os.W_OK):
        raise PermissionError(f"destination snapshot entry is read-only: {dest_dir}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dst_ranked = dest_dir / "ranked.parquet"
    dst_mols = dest_dir / "molecules.parquet"
    _atomic_copy_file(src_ranked, dst_ranked)
    _atomic_copy_file(src_mols, dst_mols)

    extra_meta: dict[str, Any] = {
        "registered_from": str(src),
        "registered_utc": _utc_now(),
    }
    if is_casmi and rec_path is not None:
        extra_meta["reviewer_pass_record"] = str(rec_path.resolve())
        extra_meta["reviewer_pass_record_sha256"] = DC.file_sha256(rec_path)

    existing_ds[safe_mode] = _build_entry_metadata(
        profile_dir,
        safe_ds,
        safe_mode,
        "live_stage_run",
        dst_ranked,
        dst_mols,
        is_casmi=is_casmi,
        extra=extra_meta,
    )
    entries[safe_ds] = existing_ds
    manifest["entries"] = entries
    manifest["source"] = _manifest_source_label(entries)
    manifest["git_commit"] = _git_commit()
    manifest["built_utc"] = _utc_now()
    DC._atomic_write_json(mf_path, manifest)

    if read_only:
        set_tree_read_only(profile_dir)
        log(f"[frozen_baselines] locked read-only: {profile_dir}")
    log(
        f"[frozen_baselines] registered live {safe_profile}/{safe_ds}/{safe_mode} "
        f"({existing_ds[safe_mode]['n_molecules']:,} mols, {existing_ds[safe_mode]['n_ranked_rows']:,} rows)"
    )
    return manifest


# Alias for ergonomics (`install` == `register_live`)
install = register_live


def build_casmi_baselines(
    profile: str = "wave_d_s4_t1a",
    out_root: str | Path | None = None,
    *,
    datasets: Sequence[str] = CASMI_DATASETS,
    modes: Sequence[str] = VALID_MODES,
    view: str = "up_to_3_spectra",
    eval_runs_root: str | Path | None = None,
    casmi_locked: bool = False,
    reviewer_pass_record: str | Path | None = None,
    read_only: bool = True,
    overwrite: bool = False,
    keep: int = 100,
    processes: int | None = None,
    threads: int | None = None,
    stage_runner=None,
    log=print,
) -> dict[str, Any]:
    """Build and atomically register locked read-only CASMI baseline `ranked_dirs` via `isomer_rank.stage.run`.

    STRICT CASMI LOCK: fails closed with `PermissionError` unless BOTH `casmi_locked=True` AND a verified
    `reviewer_pass_record` file containing an explicit `PASS` verdict are supplied.
    """
    safe_profile = DC._validate_safe_name(profile, kind="profile name")
    safe_view = DC._validate_safe_name(view, kind="view name")
    mode_list = _validate_modes(modes)
    ds_list = [DC._validate_safe_name(d, kind="dataset name") for d in datasets]
    if not ds_list:
        raise ValueError("datasets must not be empty")
    for d in ds_list:
        if not _is_casmi(d):
            raise ValueError(f"build_casmi_baselines only accepts CASMI datasets (expected {CASMI_DATASETS}, got {d!r})")
    if isinstance(keep, bool) or int(keep) < J.CUT:
        raise ValueError(f"keep must be an integer >= {J.CUT}, got {keep!r}")

    rec_path = Path(reviewer_pass_record) if reviewer_pass_record is not None else None
    # Enforce strict CASMI lock BEFORE touching any file, config, or directory!
    J.enforce_casmi_guard(ds_list, casmi_locked=bool(casmi_locked), reviewer_pass_record=rec_path)

    base_out = DEFAULT_OUT_ROOT if out_root is None else Path(out_root).expanduser().resolve()
    profile_dir = DC._check_within_dir(base_out, base_out / safe_profile)
    DC._check_not_readonly_inputs(profile_dir)
    _check_writable_profile_dir(profile_dir)

    runs_base = Path(eval_runs_root).expanduser().resolve() if eval_runs_root is not None else (INPUTS / "evaluation_runs")
    if stage_runner is None:
        from pipeline.isomer_rank import stage as rank_stage

        runner = rank_stage.run
    else:
        runner = stage_runner

    def _hide_for(ds_run_dir: Path, mode: str) -> Path | bool:
        if mode == "nolib":
            return False
        hp = ds_run_dir / f"hide_{mode}.parquet"
        if not hp.is_file():
            raise FileNotFoundError(f"CASMI hide file not found for {mode!r}: {hp}")
        return hp

    manifest: dict[str, Any] = {}
    for ds in ds_list:
        ds_run_dir = runs_base / ds / safe_view
        cand_dir = ds_run_dir / "formula_to_isomer"
        spec_dir = ds_run_dir / "spectra"
        if not cand_dir.is_dir():
            raise FileNotFoundError(f"CASMI formula_to_isomer directory not found: {cand_dir}")
        if not spec_dir.is_dir():
            raise FileNotFoundError(f"CASMI spectra directory not found: {spec_dir}")

        hides = {m: _hide_for(ds_run_dir, m) for m in mode_list}
        with tempfile.TemporaryDirectory(prefix=f"casmi_baseline_{ds}_") as tmp_stage:
            stage_root = Path(tmp_stage)
            primary_mode = mode_list[0]
            primary_out = stage_root / primary_mode
            extra_hides = {m: (hides[m], stage_root / m) for m in mode_list[1:]}
            log(f"[frozen_baselines] running stage.run for {safe_profile!r} on {ds} ({mode_list})...")
            runner(
                cand_dir,
                spec_dir,
                primary_out,
                hide=hides[primary_mode],
                extra_hides=extra_hides or None,
                profile=safe_profile,
                keep=int(keep),
                processes=processes,
                threads=threads,
                log=log,
            )
            for m in mode_list:
                manifest = register_live(
                    safe_profile,
                    ds,
                    m,
                    stage_root / m,
                    base_out,
                    casmi_locked=True,
                    reviewer_pass_record=rec_path,
                    read_only=False,
                    overwrite=overwrite,
                    log=log,
                )

    if read_only:
        set_tree_read_only(profile_dir)
        log(f"[frozen_baselines] locked read-only: {profile_dir}")
    return manifest


def resolve_baseline_dirs_with_meta(
    profile: str,
    datasets: Sequence[str],
    modes: Sequence[str] = ("noref",),
    *,
    root: str | Path | None = None,
    casmi_locked: bool = False,
    reviewer_pass_record: str | Path | None = None,
    verify_hashes: bool = True,
) -> tuple[dict[tuple[str, str], Path], dict[str, Any]]:
    """Resolve and integrity-verify `(dataset, mode) -> Path` baseline dirs plus manifest metadata."""
    safe_profile = DC._validate_safe_name(profile, kind="profile name")
    ds_list = [DC._validate_safe_name(d, kind="dataset name") for d in datasets]
    mode_list = _validate_modes(modes)
    rec_path = Path(reviewer_pass_record) if reviewer_pass_record is not None else None

    # Enforce strict CASMI lock BEFORE touching any snapshot files
    J.enforce_casmi_guard(ds_list, casmi_locked=bool(casmi_locked), reviewer_pass_record=rec_path)

    profile_dir = _resolve_profile_dir(safe_profile, root=root)
    manifest = _load_manifest(profile_dir, safe_profile)
    entries = manifest["entries"]

    resolved: dict[tuple[str, str], Path] = {}
    entry_sources: dict[tuple[str, str], str] = {}
    for ds in ds_list:
        ds_entries = entries.get(ds)
        if not isinstance(ds_entries, Mapping):
            raise KeyError(f"dataset {ds!r} not found in frozen baseline {safe_profile!r} ({profile_dir})")
        for mode in mode_list:
            entry = ds_entries.get(mode)
            if not isinstance(entry, Mapping):
                raise KeyError(
                    f"mode {mode!r} for dataset {ds!r} not found in frozen baseline {safe_profile!r} ({profile_dir})"
                )
            # Defense-in-depth: also honor manifest's `is_casmi` flag even if name was aliased
            if bool(entry.get("is_casmi", False)):
                J.enforce_casmi_guard([f"casmi:{ds}"], casmi_locked=bool(casmi_locked), reviewer_pass_record=rec_path)
            entry_dir = _verify_entry_files(
                profile_dir,
                entry,
                dataset=ds,
                mode=mode,
                verify_hashes=verify_hashes,
                casmi_locked=bool(casmi_locked),
                reviewer_pass_record=rec_path,
            )
            resolved[(ds, mode)] = entry_dir
            entry_sources[(ds, mode)] = str(entry.get("source", manifest.get("source", "unknown")))

    unique_sources = sorted(set(entry_sources.values()))
    effective_source = unique_sources[0] if len(unique_sources) == 1 else "mixed"
    meta = {
        "profile": safe_profile,
        "profile_dir": str(profile_dir),
        "manifest_source": str(manifest.get("source", "unknown")),
        "effective_source": effective_source,
        "all_live_stage_run": bool(unique_sources == ["live_stage_run"]),
        "profile_sha256": manifest.get("profile_sha256"),
        "git_commit": manifest.get("git_commit"),
        "built_utc": manifest.get("built_utc"),
        "verified_hashes": bool(verify_hashes),
    }
    return resolved, meta


def resolve_baseline_dirs(
    profile: str,
    datasets: Sequence[str],
    modes: Sequence[str] = ("noref",),
    *,
    root: str | Path | None = None,
    casmi_locked: bool = False,
    reviewer_pass_record: str | Path | None = None,
    verify_hashes: bool = True,
) -> dict[tuple[str, str], Path]:
    """Return verified `(dataset, mode) -> Path` mapping for a frozen baseline snapshot.

    Enforces strict CASMI lock and verifies SHA-256 hashes of `ranked.parquet` and `molecules.parquet`
    when `verify_hashes=True`.
    """
    resolved, _ = resolve_baseline_dirs_with_meta(
        profile,
        datasets,
        modes,
        root=root,
        casmi_locked=casmi_locked,
        reviewer_pass_record=reviewer_pass_record,
        verify_hashes=verify_hashes,
    )
    return resolved


def verify_snapshot(
    profile: str,
    *,
    root: str | Path | None = None,
    datasets: Sequence[str] | None = None,
    casmi_locked: bool = False,
    reviewer_pass_record: str | Path | None = None,
) -> dict[str, Any]:
    """Verify manifest schema, CASMI locks, file presence, SHA-256 digests, and parquet row counts."""
    safe_profile = DC._validate_safe_name(profile, kind="profile name")
    rec_path = Path(reviewer_pass_record) if reviewer_pass_record is not None else None
    if datasets is not None:
        ds_req = [DC._validate_safe_name(d, kind="dataset name") for d in datasets]
        J.enforce_casmi_guard(ds_req, casmi_locked=bool(casmi_locked), reviewer_pass_record=rec_path)
    else:
        ds_req = None

    profile_dir = _resolve_profile_dir(safe_profile, root=root)
    manifest = _load_manifest(profile_dir, safe_profile)
    entries = manifest["entries"]

    check_ds = ds_req if ds_req is not None else sorted(entries.keys())
    if not check_ds:
        raise ValueError(f"frozen baseline {safe_profile!r} has no datasets to verify")

    # Fail closed if any inspected dataset is CASMI (by name or `is_casmi` flag) without valid CASMI lock
    casmi_found: list[str] = []
    for ds in check_ds:
        ds_map = entries.get(ds)
        if not isinstance(ds_map, Mapping):
            raise KeyError(f"dataset {ds!r} not in frozen baseline {safe_profile!r}")
        if _is_casmi(ds) or any(bool(e.get("is_casmi", False)) for e in ds_map.values() if isinstance(e, Mapping)):
            casmi_found.append(ds if _is_casmi(ds) else f"casmi:{ds}")
    if casmi_found:
        J.enforce_casmi_guard(casmi_found, casmi_locked=bool(casmi_locked), reviewer_pass_record=rec_path)

    verified_count = 0
    for ds in check_ds:
        ds_map = entries[ds]
        for mode, entry in sorted(ds_map.items()):
            _validate_mode(mode)
            entry_dir = _verify_entry_files(
                profile_dir,
                entry,
                dataset=ds,
                mode=mode,
                verify_hashes=True,
                casmi_locked=bool(casmi_locked),
                reviewer_pass_record=rec_path,
            )
            n_mol = int(pq.ParquetFile(entry_dir / "molecules.parquet").metadata.num_rows)
            n_rows = int(pq.ParquetFile(entry_dir / "ranked.parquet").metadata.num_rows)
            if n_mol != int(entry["n_molecules"]):
                raise ValueError(f"{ds}/{mode}: molecules count {n_mol} != manifest {entry['n_molecules']}")
            if n_rows != int(entry["n_ranked_rows"]):
                raise ValueError(f"{ds}/{mode}: ranked row count {n_rows} != manifest {entry['n_ranked_rows']}")
            verified_count += 1

    return {
        "ok": True,
        "profile": safe_profile,
        "profile_dir": str(profile_dir),
        "source": manifest.get("source"),
        "datasets": check_ds,
        "entries_verified": verified_count,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build, register, verify, and resolve frozen baseline ranked_dirs snapshots.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build-from-cube", help="Build exact verified dev04 baseline dirs from build/dev04_cube")
    pb.add_argument("--profile", default="wave_d_s4_t1a", help="Profile / preset name (default: wave_d_s4_t1a)")
    pb.add_argument("--out", type=Path, default=DEFAULT_OUT_ROOT, help="Frozen baselines root dir (<out>/<profile>/...)")
    pb.add_argument("--cube", type=Path, default=None, help="Optional dev04_cube directory")
    pb.add_argument("--modes", default="noref,twins,nolib", help="Comma-separated library modes")
    pb.add_argument("--datasets", default=None, help="Optional comma-separated subset of DEV_DATASETS")
    pb.add_argument("--keep", type=int, default=100, help="Top-K ranked candidates stored per molecule (default: 100)")
    pb.add_argument("--read-only", action="store_true", help="Lock snapshot files and dirs read-only (chmod a-w)")

    pr = sub.add_parser("register-live", help="Atomically register a live stage.run() output dir into canonical layout")
    pr.add_argument("--profile", required=True, help="Profile name")
    pr.add_argument("--dataset", required=True, help="Dataset name")
    pr.add_argument("--mode", choices=VALID_MODES, required=True, help="Library mode")
    pr.add_argument("--src-dir", type=Path, required=True, help="Live stage.run() output dir containing ranked.parquet & molecules.parquet")
    pr.add_argument("--out", type=Path, default=DEFAULT_OUT_ROOT, help="Frozen baselines root dir (<out>/<profile>/...)")
    pr.add_argument("--casmi-locked", action="store_true", help="Required for CASMI datasets alongside --reviewer-pass-record")
    pr.add_argument("--reviewer-pass-record", type=Path, default=None, help="Reviewer PASS verdict file (required for CASMI)")
    pr.add_argument("--read-only", action="store_true", help="Lock snapshot files and dirs read-only after registration")
    pr.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing (dataset, mode) entry")

    pc = sub.add_parser("build-casmi-locked", help="Build and register locked read-only CASMI baseline ranked_dirs via stage.run")
    pc.add_argument("--profile", default="wave_d_s4_t1a", help="Profile name (e.g., wave_d_s4 or wave_d_s4_t1a)")
    pc.add_argument("--out", type=Path, default=DEFAULT_OUT_ROOT, help="Frozen baselines root dir (<out>/<profile>/...)")
    pc.add_argument("--datasets", default=",".join(CASMI_DATASETS), help="Comma-separated CASMI datasets")
    pc.add_argument("--modes", default=",".join(VALID_MODES), help="Comma-separated library modes")
    pc.add_argument("--view", default="up_to_3_spectra", help="Evaluation view name (default: up_to_3_spectra)")
    pc.add_argument("--eval-runs-root", type=Path, default=None, help="Optional evaluation_runs root dir")
    pc.add_argument("--keep", type=int, default=100, help="Top-K ranked candidates stored per molecule (default: 100)")
    pc.add_argument("--processes", type=int, default=None)
    pc.add_argument("--threads", type=int, default=None)
    pc.add_argument("--casmi-locked", action="store_true", help="Required alongside --reviewer-pass-record")
    pc.add_argument("--reviewer-pass-record", type=Path, default=None, help="Reviewer PASS verdict file (required)")
    pc.add_argument("--no-read-only", action="store_true", help="Do not lock snapshot read-only after build")
    pc.add_argument("--overwrite", action="store_true", help="Allow overwriting existing (dataset, mode) entries")

    pv = sub.add_parser("verify", help="Verify manifest schema and SHA-256 integrity of a frozen baseline snapshot")
    pv.add_argument("--profile", required=True)
    pv.add_argument("--root", type=Path, default=None)
    pv.add_argument("--datasets", default=None)
    pv.add_argument("--casmi-locked", action="store_true")
    pv.add_argument("--reviewer-pass-record", type=Path, default=None)

    ps = sub.add_parser("resolve", help="Resolve verified (dataset, mode) -> Path entries as JSON")
    ps.add_argument("--profile", required=True)
    ps.add_argument("--datasets", default=",".join(DEV_DATASETS))
    ps.add_argument("--modes", default="noref")
    ps.add_argument("--root", type=Path, default=None)
    ps.add_argument("--casmi-locked", action="store_true")
    ps.add_argument("--reviewer-pass-record", type=Path, default=None)
    ps.add_argument("--no-verify-hashes", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "build-from-cube":
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        ds = [d.strip() for d in args.datasets.split(",") if d.strip()] if args.datasets else None
        mf = build_from_cube(
            args.profile,
            args.out,
            cube_dir=args.cube,
            modes=modes,
            datasets=ds,
            keep=args.keep,
            read_only=args.read_only,
        )
        print(json.dumps({
            "profile": mf["profile"],
            "source": mf["source"],
            "verification": mf["verification"],
            "datasets": sorted(mf["entries"].keys()),
        }, indent=2))
        return 0

    if args.cmd == "register-live":
        mf = register_live(
            args.profile,
            args.dataset,
            args.mode,
            args.src_dir,
            args.out,
            casmi_locked=args.casmi_locked,
            reviewer_pass_record=args.reviewer_pass_record,
            read_only=args.read_only,
            overwrite=args.overwrite,
        )
        print(json.dumps({
            "profile": mf["profile"],
            "source": mf["source"],
            "registered": f"{args.dataset}/{args.mode}",
        }, indent=2))
        return 0

    if args.cmd == "build-casmi-locked":
        ds = [d.strip() for d in args.datasets.split(",") if d.strip()]
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        mf = build_casmi_baselines(
            args.profile,
            args.out,
            datasets=ds,
            modes=modes,
            view=args.view,
            eval_runs_root=args.eval_runs_root,
            casmi_locked=args.casmi_locked,
            reviewer_pass_record=args.reviewer_pass_record,
            read_only=not args.no_read_only,
            overwrite=args.overwrite,
            keep=args.keep,
            processes=args.processes,
            threads=args.threads,
        )
        print(json.dumps({
            "profile": mf["profile"],
            "source": mf["source"],
            "datasets": sorted(mf["entries"].keys()),
            "read_only": not args.no_read_only,
        }, indent=2))
        return 0

    if args.cmd == "verify":
        ds = [d.strip() for d in args.datasets.split(",") if d.strip()] if args.datasets else None
        res = verify_snapshot(
            args.profile,
            root=args.root,
            datasets=ds,
            casmi_locked=args.casmi_locked,
            reviewer_pass_record=args.reviewer_pass_record,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "resolve":
        ds = [d.strip() for d in args.datasets.split(",") if d.strip()]
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        resolved, meta = resolve_baseline_dirs_with_meta(
            args.profile,
            ds,
            modes,
            root=args.root,
            casmi_locked=args.casmi_locked,
            reviewer_pass_record=args.reviewer_pass_record,
            verify_hashes=not args.no_verify_hashes,
        )
        print(json.dumps({
            "meta": meta,
            "dirs": {f"{d}/{m}": str(p) for (d, m), p in sorted(resolved.items())},
        }, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
