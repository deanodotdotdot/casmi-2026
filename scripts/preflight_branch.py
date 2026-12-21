#!/usr/bin/env python3
"""Automated pre-review gate for experiment and infrastructure branches.

Workers run this script and obtain exit code `0` BEFORE requesting an independent
Opus 5.5 review. It catches recurring mechanical blockers automatically:
  1. `final_slice_t1.txt` references in code must resolve via `identity.load_protected()`
     (rejects raw file reading / line-matching; skips comments, docstrings, and backticked text).
  2. New/modified dev scripts must not read locked `casmi*` / `external_check` data
     (accepts exclusion filters like `!=` / `not in` / `assert not`, `collect_banned_keys()`,
     explicit exclusion-only `catalog.answers()` annotations, defensive `PermissionError` guards,
     and post-PASS locked CASMI scripts accompanied by a `rev_*_pass.json` record or `--allow-locked-casmi`).
  3. Branch diff must not cast `ctx["short"]` via `np.asarray(ctx["short"], dtype=bool)`
     (directs callers to `pipeline.evaluation.cube_hooks.shortlist_mask`).
  4. Changed/added `pipeline/results/*/summary.json` files must pass
     `summary_registry.validate_summary`, point `commit` at a branch commit (not
     `main`'s merge-base), and reference existing git-tracked files.
  5. Added `graveyard.jsonl` lines (in `graveyard.jsonl` or added in changed `README.md`)
     must match the exact 9-key schema with a valid `ref` path and unique `id`.
  6. Production code changes (`pipeline/isomer_rank/`, `pipeline/subformula_ranker/`,
     `pipeline/formula_to_isomer/`, `pipeline/deploy/`, `pipeline/glacier/`, `pipeline/formula/`,
     `pipeline/formula_rank/`, `pipeline/flare/`, `pipeline/iceberg/`, `pipeline/spectra/`,
     `pipeline/aprior/`, `pipeline/profiles/`, `pipeline/config.py`, `pipeline/run.py`,
     `pipeline/submission.py`) are statically checked for the presence of default-OFF
     invariance and live-vs-cached/offline parity tests under `pipeline/tests/` (and
     those tests are executed when `--run-invariance` is passed).
  7. Changed/added `pipeline/results/*/README.md` files citing `judge.py` must explicitly state
     incremental vs full-stack baseline framing (`vs 0.492`, `incremental`, `cumulative`, etc.).

Usage:
  .venv/bin/python scripts/preflight_branch.py
  .venv/bin/python scripts/preflight_branch.py --base main --result-dir pipeline/results/<exp>
  .venv/bin/python scripts/preflight_branch.py --run-invariance
  .venv/bin/python scripts/preflight_branch.py --json
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import re
import subprocess
import sys
import tempfile
import tokenize
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[1]

GRAVEYARD_KEYS: tuple[str, ...] = (
    "id",
    "date",
    "track",
    "idea",
    "verdict",
    "evidence",
    "why_failed",
    "rule",
    "ref",
)
GRAVEYARD_KEY_SET: frozenset[str] = frozenset(GRAVEYARD_KEYS)
GRAVEYARD_VERDICTS: frozenset[str] = frozenset({"DROP", "DEAD", "INCONCLUSIVE", "DROP_POLICY"})
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

PROD_CODE_PREFIXES: tuple[str, ...] = (
    "pipeline/isomer_rank/",
    "pipeline/subformula_ranker/",
    "pipeline/formula_to_isomer/",
    "pipeline/deploy/",
    "pipeline/glacier/",
    "pipeline/formula/",
    "pipeline/formula_rank/",
    "pipeline/flare/",
    "pipeline/iceberg/",
    "pipeline/spectra/",
    "pipeline/aprior/",
    "pipeline/profiles/",
)
PROD_CODE_FILES: frozenset[str] = frozenset(
    {
        "pipeline/config.py",
        "pipeline/run.py",
        "pipeline/submission.py",
    }
)

_SHORT_BOOL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"""np\.(?:as)?array\(\s*[^,\n]*\bshort\b[^,\n]*,\s*(?:dtype\s*=\s*)?bool\b"""),
    re.compile(r"""ctx(?:\[\s*["']short["']\s*\]|\.get\(\s*["']short["'][^)]*\))\.astype\(\s*bool\s*\)"""),
)

_RAW_FINAL_SLICE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"""open\([^)]*final_slice_t1\.txt"""),
    re.compile(r"""final_slice_t1\.txt[^\n]*\.(?:read_text|readlines|splitlines)\("""),
    re.compile(r"""read_csv\([^)]*final_slice_t1\.txt"""),
)

_CASMI_EXCLUSION_MARKERS: tuple[str, ...] = (
    "casmi-exclusion-only",
    "answer keys only",
    "never read spectra",
    "exclusion-only",
    "exclusion only",
    "collect_banned_keys(",
)

_CASMI_FORBIDDEN_READ_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"""catalog\.spectra\([^)]*casmi""", re.IGNORECASE),
    re.compile(r"""read_parquet\([^)]*casmi""", re.IGNORECASE),
    re.compile(r"""read_csv\([^)]*casmi""", re.IGNORECASE),
    re.compile(r"""--tier\s+casmi""", re.IGNORECASE),
    re.compile(r"""casmi_reach_v2_cache""", re.IGNORECASE),
    re.compile(r"""["'](?:casmi2022|casmi2017|casmi_2022|casmi_2017|casmi_2022_transfer)["']""", re.IGNORECASE),
    re.compile(r"""["']external_check["']"""),
)

_DEFENSIVE_OR_EXCLUSION_CASMI_LINE_RE = re.compile(
    r"""(?:raise\s+(?:PermissionError|ValueError|RuntimeError)|assert_no_casmi_dataset|STRICT CASMI LOCK|refused\s+dataset|0\s+CASMI|zero\s+CASMI|casmi.*lock|!=|\bnot\s+in\b|\bassert\s+not\b|collect_banned_keys\()""",
    re.IGNORECASE,
)

_JUDGE_BASELINE_FRAMING_RE = re.compile(
    r"""(?:\bincremental\b|\bfull[- ]stack\b|\bcumulative\b|\bvs\.?\s*0\.49\d\b|\bvs\.?\s*wave_d_s4|\bdelta\s+vs\b|\bover\s+baseline\b|\bbaseline\s*:)""",
    re.IGNORECASE,
)

_PARITY_TEST_KEYWORDS_RE = re.compile(
    r"""(?:parity|live_vs_cached|live_vs_offline|cached_vs_live|offline_vs_live)""",
    re.IGNORECASE,
)
_PARITY_ASSERT_RE = re.compile(
    r"""(?:assert_allclose|np\.allclose|max_diff|max_abs_diff|1e-[56789]|==\s*0\.0|array_equal)""",
    re.IGNORECASE,
)
_INVARIANCE_TEST_RE = re.compile(
    r"""(?:invariance|default_off|bit_exact|noop|max_abs_diff\s*==\s*0|array_equal|weight\s*=\s*0\.0)""",
    re.IGNORECASE,
)

_BACKTICK_PATH_RE = re.compile(r"`((?:pipeline|scripts)/[A-Za-z0-9_./-]+\.(?:py|json|md|sh|jsonl))`")


@dataclass
class CheckResult:
    name: str
    passed: bool
    summary: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _git(repo_root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "--no-optional-locks", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=check,
    )


def _changed_files(repo_root: Path, base: str) -> list[str]:
    res = _git(repo_root, "diff", "--name-only", "--diff-filter=ACMR", f"{base}...HEAD")
    return [line.strip() for line in res.stdout.splitlines() if line.strip()]


def _parse_added_lines_by_file(diff_text: str) -> dict[str, list[tuple[int, str]]]:
    """Return `{rel_path: [(new_lineno, added_line_without_plus), ...]}` from unified diff."""
    out: dict[str, list[tuple[int, str]]] = {}
    cur_file: str | None = None
    cur_line = 0
    for raw in diff_text.splitlines():
        if raw.startswith("+++ b/"):
            cur_file = raw[6:].strip()
            out.setdefault(cur_file, [])
        elif raw.startswith("+++ "):
            cur_file = None
        elif raw.startswith("@@ "):
            m = re.search(r"\+(\d+)", raw)
            cur_line = int(m.group(1)) if m else 0
        elif cur_file is not None:
            if raw.startswith("+") and not raw.startswith("+++"):
                out[cur_file].append((cur_line, raw[1:]))
                cur_line += 1
            elif not raw.startswith("-"):
                cur_line += 1
    return out


def _is_excluded_from_code_scan(rel_path: str) -> bool:
    return (
        rel_path.startswith("pipeline/tests/")
        or rel_path == "scripts/preflight_branch.py"
        or not rel_path.endswith(".py")
    )


def _docstring_line_numbers(text: str) -> set[int]:
    """Return 1-based line numbers belonging to module/class/function docstrings or standalone string expressions."""
    doc_lines: set[int] = set()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return doc_lines
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            start = getattr(node, "lineno", 0)
            end = getattr(node, "end_lineno", start) or start
            doc_lines.update(range(start, end + 1))
    return doc_lines


def _strip_python_comment_and_backticks(line: str) -> str:
    """Strip inline `#` comment (outside string literals) and backticked doc spans from one Python line."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(line).readline))
        for tok in tokens:
            if tok.type == tokenize.COMMENT:
                line = line[: tok.start[1]]
                break
    except (tokenize.TokenError, IndentationError):
        pass
    return re.sub(r"`[^`]*`", "", line)


def _has_reviewer_pass_record(repo_root: Path, rel_path: str) -> bool:
    """Return True if a `rev_*_pass.json` reviewer PASS record exists in the script's result directory."""
    p = repo_root / rel_path
    parts = Path(rel_path).parts
    search_dirs: list[Path] = [p.parent]
    if len(parts) >= 3 and parts[0] == "pipeline" and parts[1] == "results":
        search_dirs.append(repo_root / parts[0] / parts[1] / parts[2])
    for d in search_dirs:
        if not d.is_dir():
            continue
        for pat in ("rev_*pass*.json", "*reviewer*pass*.json", "reviewer_pass_record.*"):
            for cand in d.glob(pat):
                if cand.is_file():
                    return True
    return False


def _check_final_slice_t1(repo_root: Path, added_by_file: dict[str, list[tuple[int, str]]]) -> CheckResult:
    errors: list[str] = []
    for rel, lines in sorted(added_by_file.items()):
        if _is_excluded_from_code_scan(rel):
            continue
        full_path = repo_root / rel
        if not full_path.is_file():
            continue
        text = full_path.read_text(encoding="utf-8", errors="replace")
        doc_lines = _docstring_line_numbers(text)

        hit_lines: list[tuple[int, str]] = []
        for ln, txt in lines:
            if ln in doc_lines:
                continue
            code = _strip_python_comment_and_backticks(txt)
            if "final_slice_t1.txt" in code:
                hit_lines.append((ln, code))
        if not hit_lines:
            continue

        has_load_protected = ("load_protected(" in text) or ("collect_banned_keys(" in text)
        if not has_load_protected:
            first_ln = hit_lines[0][0]
            errors.append(
                f"{rel}:{first_ln}: references `final_slice_t1.txt` without calling `identity.load_protected()`. "
                "Resolve protected keys via `pipeline.evaluation.identity.load_protected()` instead of raw line-matching."
            )
            continue
        for ln, code in hit_lines:
            for pat in _RAW_FINAL_SLICE_PATTERNS:
                if pat.search(code):
                    errors.append(
                        f"{rel}:{ln}: raw file read on `final_slice_t1.txt` (`{code.strip()}`). "
                        "Use `identity.load_protected()` instead."
                    )
                    break
    return CheckResult(
        name="final_slice_t1_protected",
        passed=not errors,
        summary=(
            "All `final_slice_t1.txt` code references resolve via `identity.load_protected()`."
            if not errors
            else f"Found {len(errors)} raw `final_slice_t1.txt` reference(s)."
        ),
        errors=errors,
    )


def _check_forbidden_casmi_reads(
    repo_root: Path,
    added_by_file: dict[str, list[tuple[int, str]]],
    *,
    allow_locked_casmi: bool = False,
) -> CheckResult:
    errors: list[str] = []
    for rel, lines in sorted(added_by_file.items()):
        if _is_excluded_from_code_scan(rel) or rel == "pipeline/evaluation/judge.py":
            continue
        if allow_locked_casmi or _has_reviewer_pass_record(repo_root, rel):
            continue
        full_path = repo_root / rel
        if not full_path.is_file():
            continue
        text = full_path.read_text(encoding="utf-8", errors="replace")
        doc_lines = _docstring_line_numbers(text)
        text_lower = text.lower()
        has_excl_annotation = any(m in text_lower for m in _CASMI_EXCLUSION_MARKERS)
        uses_answers_only = (
            ("catalog.answers(" in text or "collect_banned_keys(" in text)
            and "catalog.spectra(" not in text
            and "casmi_reach_v2_cache" not in text_lower
        )
        for ln, txt in lines:
            if ln in doc_lines:
                continue
            code = _strip_python_comment_and_backticks(txt).strip()
            if not code:
                continue
            if _DEFENSIVE_OR_EXCLUSION_CASMI_LINE_RE.search(code):
                continue
            if re.search(r"""if\s+["']casmi["']\s+in\b""", code, re.IGNORECASE) and "PermissionError" in text:
                continue
            for pat in _CASMI_FORBIDDEN_READ_PATTERNS:
                if pat.search(code):
                    if has_excl_annotation and uses_answers_only:
                        if pat.pattern == r"""["']external_check["']""" or "catalog.answers(" in code:
                            continue
                    errors.append(
                        f"{rel}:{ln}: forbidden CASMI / external_check reference (`{code}`). "
                        "Dev scripts must never read CASMI spectra or evaluate external_check; "
                        "mining scripts excluding answer keys must use `catalog.answers()` with an explicit "
                        "`# casmi-exclusion-only` / `answer keys ONLY` annotation (or a committed `rev_*_pass.json` "
                        "record for post-PASS locked external checks)."
                    )
                    break
    return CheckResult(
        name="no_forbidden_casmi_reads",
        passed=not errors,
        summary=(
            "Zero forbidden CASMI / external_check reads in new/modified scripts."
            if not errors
            else f"Found {len(errors)} forbidden CASMI / external_check read(s)."
        ),
        errors=errors,
    )


def _check_shortlist_bool_cast(repo_root: Path, added_by_file: dict[str, list[tuple[int, str]]]) -> CheckResult:
    errors: list[str] = []
    for rel, lines in sorted(added_by_file.items()):
        if _is_excluded_from_code_scan(rel):
            continue
        full_path = repo_root / rel
        doc_lines = _docstring_line_numbers(full_path.read_text(encoding="utf-8", errors="replace")) if full_path.is_file() else set()
        for ln, txt in lines:
            if ln in doc_lines:
                continue
            code_part = _strip_python_comment_and_backticks(txt)
            for pat in _SHORT_BOOL_PATTERNS:
                if pat.search(code_part):
                    errors.append(
                        f"{rel}:{ln}: forbidden bool cast on `ctx['short']` (`{code_part.strip()}`). "
                        "`judge.py` passes `ctx['short']` as integer indices; use "
                        "`pipeline.evaluation.cube_hooks.shortlist_mask(n, ctx)` instead."
                    )
                    break
    return CheckResult(
        name="no_shortlist_bool_cast",
        passed=not errors,
        summary=(
            "No `np.asarray(ctx['short'], dtype=bool)` anti-pattern found."
            if not errors
            else f"Found {len(errors)} `ctx['short']` bool-cast bug(s)."
        ),
        errors=errors,
    )


def _check_summary_json(
    repo_root: Path,
    base: str,
    changed_files: Sequence[str],
    result_dir: Path | None,
) -> CheckResult:
    if str(REPO_ROOT_DEFAULT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT_DEFAULT))
    from pipeline.results import summary_registry as SR

    errors: list[str] = []
    summary_paths: list[Path] = []
    for rel in changed_files:
        parts = Path(rel).parts
        if len(parts) == 4 and parts[0] == "pipeline" and parts[1] == "results" and parts[3] == "summary.json":
            p = repo_root / rel
            if p.is_file():
                summary_paths.append(p)

    if result_dir is not None:
        rd = result_dir if result_dir.is_absolute() else (repo_root / result_dir)
        sp = rd / "summary.json"
        if not sp.is_file():
            errors.append(f"{sp.relative_to(repo_root) if sp.is_relative_to(repo_root) else sp}: missing summary.json")
        elif sp not in summary_paths:
            summary_paths.append(sp)

    if not summary_paths and not errors:
        return CheckResult(
            name="summary_json_valid",
            passed=True,
            summary="No changed/added `pipeline/results/*/summary.json` files to validate.",
        )

    head_sha = _git(repo_root, "rev-parse", "HEAD").stdout.strip()
    mb_res = _git(repo_root, "merge-base", base, "HEAD", check=False)
    merge_base = mb_res.stdout.strip() if mb_res.returncode == 0 else ""

    for sp in summary_paths:
        rel_sp = sp.relative_to(repo_root).as_posix() if sp.is_relative_to(repo_root) else str(sp)
        try:
            data = json.loads(sp.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"{rel_sp}: invalid JSON ({exc})")
            continue

        schema_errs = SR.validate_summary(data, root=repo_root, check_paths=True)
        for e in schema_errs:
            errors.append(f"{rel_sp}: {e}")

        commit = str(data.get("commit", "")).strip()
        if commit:
            rev = _git(repo_root, "rev-parse", "--verify", f"{commit}^{{commit}}", check=False)
            if rev.returncode != 0:
                errors.append(f"{rel_sp}: commit {commit!r} does not exist in git history")
            else:
                full_commit = rev.stdout.strip()
                anc_head = _git(repo_root, "merge-base", "--is-ancestor", full_commit, "HEAD", check=False)
                if anc_head.returncode != 0:
                    errors.append(f"{rel_sp}: commit {commit!r} is not an ancestor of HEAD ({head_sha[:8]})")
                elif merge_base and head_sha != merge_base:
                    anc_mb = _git(repo_root, "merge-base", "--is-ancestor", full_commit, merge_base, check=False)
                    if anc_mb.returncode == 0:
                        errors.append(
                            f"{rel_sp}: commit {commit!r} is `{base}`'s merge-base ({merge_base[:8]}) or older; "
                            f"update `commit` to a commit on this branch (e.g. HEAD `{head_sha[:8]}`)."
                        )

        rec_path = data.get("record_path")
        if isinstance(rec_path, str) and rec_path.strip() and not Path(rec_path).is_absolute():
            tracked = _git(repo_root, "ls-files", "--error-unmatch", rec_path, check=False)
            if tracked.returncode != 0:
                errors.append(f"{rel_sp}: record_path `{rec_path}` is not tracked in git")

        rel_dir = sp.parent.relative_to(repo_root).as_posix() if sp.parent.is_relative_to(repo_root) else ""
        if rel_dir:
            untracked = _git(repo_root, "ls-files", "--others", "--exclude-standard", rel_dir, check=False)
            for u in untracked.stdout.splitlines():
                u = u.strip()
                if u:
                    errors.append(f"{rel_sp}: untracked file in result directory `{u}` (git add & commit it)")

        readme = sp.parent / "README.md"
        if readme.is_file():
            rtext = readme.read_text(encoding="utf-8", errors="replace")
            for ref_p in sorted(set(_BACKTICK_PATH_RE.findall(rtext))):
                if not (repo_root / ref_p).exists():
                    errors.append(f"{rel_sp}: sibling README references missing file `{ref_p}`")
                else:
                    tr = _git(repo_root, "ls-files", "--error-unmatch", ref_p, check=False)
                    if tr.returncode != 0:
                        errors.append(f"{rel_sp}: sibling README references untracked file `{ref_p}`")

    return CheckResult(
        name="summary_json_valid",
        passed=not errors,
        summary=(
            f"Validated {len(summary_paths)} `summary.json` file(s) (`experiment_summary/v1`, branch commit, git-tracked)."
            if not errors
            else f"`summary.json` validation failed with {len(errors)} error(s)."
        ),
        errors=errors,
    )


def _validate_graveyard_row(
    row: Any,
    *,
    source_label: str,
    repo_root: Path,
    existing_ids: set[str],
    seen_new_ids: set[str],
) -> list[str]:
    errs: list[str] = []
    if not isinstance(row, dict):
        return [f"{source_label}: graveyard entry must be a JSON object"]

    keys = set(row.keys())
    missing = [k for k in GRAVEYARD_KEYS if k not in keys]
    extra = sorted(keys - GRAVEYARD_KEY_SET)
    if missing:
        errs.append(f"{source_label}: missing required graveyard keys: {missing}")
    if extra:
        errs.append(f"{source_label}: unexpected extra graveyard keys: {extra} (exact 9-key schema required)")

    for k in GRAVEYARD_KEYS:
        if k in row and (not isinstance(row[k], str) or not row[k].strip()):
            errs.append(f"{source_label}: key {k!r} must be a non-empty string, got {row[k]!r}")

    date_val = str(row.get("date", ""))
    if date_val and not _DATE_RE.fullmatch(date_val):
        errs.append(f"{source_label}: date {date_val!r} must be YYYY-MM-DD")

    verdict = row.get("verdict")
    if verdict is not None and verdict not in GRAVEYARD_VERDICTS:
        errs.append(f"{source_label}: verdict {verdict!r} not in {sorted(GRAVEYARD_VERDICTS)}")

    gid = str(row.get("id", "")).strip()
    if gid:
        if gid in existing_ids or gid in seen_new_ids:
            errs.append(f"{source_label}: duplicate graveyard id {gid!r}")
        seen_new_ids.add(gid)

    ref = str(row.get("ref", "")).strip()
    if ref:
        ref_file = ref.split("#", 1)[0]
        if Path(ref_file).is_absolute() or not (repo_root / ref_file).exists():
            errs.append(f"{source_label}: ref path {ref!r} does not exist under repository root")

    return errs


def _load_base_graveyard_ids(repo_root: Path, base: str) -> set[str]:
    res = _git(repo_root, "show", f"{base}:pipeline/docs/graveyard.jsonl", check=False)
    text = ""
    if res.returncode == 0:
        text = res.stdout
    else:
        gy = repo_root / "pipeline" / "docs" / "graveyard.jsonl"
        if gy.is_file():
            text = gy.read_text(encoding="utf-8", errors="replace")
    ids: set[str] = set()
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict) and isinstance(obj.get("id"), str):
                ids.add(obj["id"])
        except json.JSONDecodeError:
            continue
    return ids


def _check_graveyard_lines(
    repo_root: Path,
    base: str,
    added_by_file: dict[str, list[tuple[int, str]]],
) -> CheckResult:
    errors: list[str] = []
    base_ids = _load_base_graveyard_ids(repo_root, base)
    seen_gy_ids: set[str] = set()
    checked_count = 0

    # 1. Check added lines in pipeline/docs/graveyard.jsonl
    for ln, txt in added_by_file.get("pipeline/docs/graveyard.jsonl", []):
        s = txt.strip()
        if not s:
            continue
        checked_count += 1
        try:
            row = json.loads(s)
        except json.JSONDecodeError as exc:
            errors.append(f"pipeline/docs/graveyard.jsonl:{ln}: invalid JSON ({exc})")
            continue
        errors.extend(
            _validate_graveyard_row(
                row,
                source_label=f"pipeline/docs/graveyard.jsonl:{ln}",
                repo_root=repo_root,
                existing_ids=base_ids,
                seen_new_ids=seen_gy_ids,
            )
        )

    # 2. Check ONLY newly added proposed graveyard JSON lines in changed/added README.md files
    seen_readme_ids: set[str] = set()
    for rel, lines in sorted(added_by_file.items()):
        if not rel.endswith("README.md"):
            continue
        for ln, raw in lines:
            stripped = raw.strip()
            if not (stripped.startswith("{") and stripped.endswith("}")):
                continue
            looks_like_gy = '"why_failed"' in stripped or ('"verdict"' in stripped and '"rule"' in stripped)
            if not looks_like_gy:
                continue
            checked_count += 1
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"{rel}:{ln}: proposed graveyard JSON is invalid ({exc})")
                continue
            errors.extend(
                _validate_graveyard_row(
                    row,
                    source_label=f"{rel}:{ln}",
                    repo_root=repo_root,
                    existing_ids=base_ids,
                    seen_new_ids=seen_readme_ids,
                )
            )

    return CheckResult(
        name="graveyard_schema_valid",
        passed=not errors,
        summary=(
            f"Validated {checked_count} added graveyard entry line(s) against exact 9-key schema."
            if checked_count and not errors
            else (
                "No proposed or added graveyard lines to validate."
                if not errors
                else f"Graveyard schema validation failed with {len(errors)} error(s)."
            )
        ),
        errors=errors,
    )


def _is_production_code_file(rel: str) -> bool:
    return rel in PROD_CODE_FILES or rel.startswith(PROD_CODE_PREFIXES)


def _check_production_invariance_and_parity(
    repo_root: Path,
    changed_files: Sequence[str],
    *,
    run_invariance: bool,
    skip_invariance: bool,
) -> CheckResult:
    prod_changed = [f for f in changed_files if _is_production_code_file(f)]
    if not prod_changed:
        return CheckResult(
            name="production_invariance_and_parity",
            passed=True,
            summary="No production code modified (check not applicable).",
        )

    errors: list[str] = []
    warnings: list[str] = []

    changed_tests = [
        f
        for f in changed_files
        if f.startswith("pipeline/tests/") and Path(f).name.startswith("test_") and f.endswith(".py")
    ]

    has_parity_test = False
    has_invariance_test = False
    for tf in changed_tests:
        tp = repo_root / tf
        if not tp.is_file():
            continue
        text = tp.read_text(encoding="utf-8", errors="replace")
        if _PARITY_TEST_KEYWORDS_RE.search(text) and _PARITY_ASSERT_RE.search(text):
            has_parity_test = True
        if _INVARIANCE_TEST_RE.search(text):
            has_invariance_test = True

    if not has_parity_test:
        errors.append(
            f"Production code changed ({', '.join(prod_changed)}), but no new/modified test under "
            "`pipeline/tests/` checks live-vs-cached/offline parity (e.g. `test_*parity*` with `allclose`/`max_diff`)."
        )

    if skip_invariance:
        warnings.append("Default-OFF invariance test check/execution skipped via `--skip-invariance`.")
    else:
        if not has_invariance_test:
            errors.append(
                f"Production code changed ({', '.join(prod_changed)}), but no new/modified test under "
                "`pipeline/tests/` checks default-OFF bit-exact invariance (`max_abs_diff == 0.0` / `default_off` / `noop`)."
            )

        if run_invariance and not errors:
            targets: list[str] = [tf for tf in changed_tests if (repo_root / tf).is_file()]
            repo_inv = repo_root / "pipeline" / "tests" / "test_repo_invariants.py"
            if repo_inv.is_file() and "pipeline/tests/test_repo_invariants.py" not in targets:
                targets.append("pipeline/tests/test_repo_invariants.py")

            if targets:
                py_bin = repo_root / ".venv" / "bin" / "python"
                python_exe = str(py_bin) if py_bin.is_file() else sys.executable
                with tempfile.TemporaryDirectory(prefix="preflight_pytest_") as tmpdir:
                    proc = subprocess.run(
                        [
                            python_exe,
                            "-B",
                            "-m",
                            "pytest",
                            "-p",
                            "no:cacheprovider",
                            "-q",
                            f"--basetemp={tmpdir}",
                            *targets,
                        ],
                        cwd=repo_root,
                        capture_output=True,
                        text=True,
                    )
                if proc.returncode != 0:
                    tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-12:]
                    errors.append("Targeted invariance/parity pytest failed:\n    " + "\n    ".join(tail))

    if errors:
        summary = f"Production invariance/parity check failed with {len(errors)} error(s)."
    elif run_invariance and not skip_invariance:
        summary = f"Statically verified and executed parity & default-OFF invariance tests for {len(prod_changed)} production file(s)."
    else:
        summary = (
            f"Statically verified presence of parity & default-OFF invariance tests for {len(prod_changed)} "
            "production file(s) (pass `--run-invariance` to execute them)."
        )

    return CheckResult(
        name="production_invariance_and_parity",
        passed=not errors,
        summary=summary,
        errors=errors,
        warnings=warnings,
    )


def _is_result_readme(rel: str) -> bool:
    parts = Path(rel).parts
    return len(parts) == 4 and parts[0] == "pipeline" and parts[1] == "results" and parts[3] == "README.md"


def _check_readme_judge_framing(
    repo_root: Path,
    changed_files: Sequence[str],
    result_dir: Path | None,
) -> CheckResult:
    errors: list[str] = []
    readmes: list[Path] = []
    for rel in changed_files:
        if _is_result_readme(rel):
            p = repo_root / rel
            if p.is_file():
                readmes.append(p)
    if result_dir is not None:
        rd = result_dir if result_dir.is_absolute() else (repo_root / result_dir)
        rp = rd / "README.md"
        if rp.is_file() and rp not in readmes:
            readmes.append(rp)

    checked = 0
    for rp in readmes:
        text = rp.read_text(encoding="utf-8", errors="replace")
        if "judge.py" not in text.lower():
            continue
        checked += 1
        if not _JUDGE_BASELINE_FRAMING_RE.search(text):
            rel = rp.relative_to(repo_root).as_posix() if rp.is_relative_to(repo_root) else str(rp)
            errors.append(
                f"{rel}: cites `judge.py` without explicitly stating incremental vs full-stack baseline framing "
                "(include e.g. `incremental`, `full-stack`, `cumulative`, or `vs 0.492` / `vs wave_d_s4...`)."
            )

    return CheckResult(
        name="readme_judge_baseline_framing",
        passed=not errors,
        summary=(
            f"Checked {checked} changed `pipeline/results/*/README.md` file(s) citing `judge.py`; baseline framing explicit."
            if not errors
            else f"Found {len(errors)} `pipeline/results/*/README.md` file(s) citing `judge.py` without baseline framing."
        ),
        errors=errors,
    )


def run_preflight(
    *,
    repo_root: Path = REPO_ROOT_DEFAULT,
    base: str = "main",
    result_dir: Path | None = None,
    run_invariance: bool = False,
    skip_invariance: bool = False,
    allow_locked_casmi: bool = False,
) -> dict[str, Any]:
    """Run all automated pre-review checks on `repo_root` against `base`."""
    repo_root = Path(repo_root).resolve()

    base_check = _git(repo_root, "rev-parse", "--verify", f"{base}^{{commit}}", check=False)
    if base_check.returncode != 0:
        return {
            "passed": False,
            "repo_root": str(repo_root),
            "base": base,
            "checks": [
                asdict(
                    CheckResult(
                        name="git_base_valid",
                        passed=False,
                        summary=f"Base ref {base!r} not found in repository.",
                        errors=[f"git rev-parse --verify {base}^{{commit}} failed: {base_check.stderr.strip()}"],
                    )
                )
            ],
        }

    changed_files = _changed_files(repo_root, base)
    diff_text = _git(repo_root, "diff", "--unified=0", f"{base}...HEAD").stdout
    added_by_file = _parse_added_lines_by_file(diff_text)

    checks = [
        _check_final_slice_t1(repo_root, added_by_file),
        _check_forbidden_casmi_reads(repo_root, added_by_file, allow_locked_casmi=allow_locked_casmi),
        _check_shortlist_bool_cast(repo_root, added_by_file),
        _check_summary_json(repo_root, base, changed_files, result_dir),
        _check_graveyard_lines(repo_root, base, added_by_file),
        _check_production_invariance_and_parity(
            repo_root,
            changed_files,
            run_invariance=run_invariance,
            skip_invariance=skip_invariance,
        ),
        _check_readme_judge_framing(repo_root, changed_files, result_dir),
    ]

    passed = all(c.passed for c in checks)
    return {
        "passed": passed,
        "repo_root": str(repo_root),
        "base": base,
        "head": _git(repo_root, "rev-parse", "--short", "HEAD").stdout.strip(),
        "changed_files": changed_files,
        "checks": [asdict(c) for c in checks],
    }


def _print_human_report(report: dict[str, Any]) -> None:
    status = "PASS" if report["passed"] else "FAIL"
    print(f"preflight_branch: {status} (base={report['base']}, head={report.get('head', '?')})")
    for chk in report["checks"]:
        tag = "PASS" if chk["passed"] else "FAIL"
        print(f"  [{tag}] {chk['name']}: {chk['summary']}")
        for w in chk.get("warnings", []):
            print(f"         WARN: {w}")
        for e in chk.get("errors", []):
            print(f"         ERROR: {e}")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Automated pre-review gate for experiment and infra branches.")
    ap.add_argument("--base", default="main", help="Base git ref to diff against (default: main)")
    ap.add_argument("--result-dir", type=Path, default=None, help="Optional explicit pipeline/results/<exp> directory")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report to stdout")
    ap.add_argument(
        "--run-invariance",
        action="store_true",
        help="Execute modified parity/invariance tests + test_repo_invariants.py when production code changes",
    )
    ap.add_argument(
        "--skip-invariance",
        action="store_true",
        help="Skip default-OFF invariance test check and execution",
    )
    ap.add_argument(
        "--allow-locked-casmi",
        action="store_true",
        help="Exempt post-PASS locked CASMI scripts even without a local rev_*_pass.json in the result dir",
    )
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT_DEFAULT, help="Override repository root path")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    report = run_preflight(
        repo_root=args.repo_root,
        base=args.base,
        result_dir=args.result_dir,
        run_invariance=args.run_invariance,
        skip_invariance=args.skip_invariance,
        allow_locked_casmi=args.allow_locked_casmi,
    )
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        _print_human_report(report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
