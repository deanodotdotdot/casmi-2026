"""The active documents in `pipeline/docs/` must name only things that exist.

A roadmap or a prompt that cites a deleted worktree, a missing file or an unknown commit sends the next agent to
evidence that is not there. These tests read the documents as text and check each reference against the checkout:

  - a Markdown link to a file in the repository must reach a file or a folder, and a link to a heading
    (`#...`, `page.md#...`) must reach a heading of that page;
  - a path in backticks under a tracked folder (`pipeline/`, `scripts/`, ...) must exist, alone or as one word of a
    command (`.venv/bin/python -I pipeline/paths.py`);
  - a commit hash in backticks must be a commit of this repository (skipped outside a git checkout). An 8-character
    session id in backticks reads as a commit: write it without backticks;
  - no document may cite a sibling worktree (`/home/dean/mass-spec-NAME`, `../mass-spec-NAME`) as a source: a worktree
    is removed when its work ends, so evidence must be committed under `pipeline/results/` first. The swarm's state
    folder `mass-spec-swarm` is not a worktree and is allowed;
  - every dead end in `graveyard.jsonl` must point at a record that exists;
  - `README.md` must link every active document.

Paths under `build/` are not checked: they are built inputs, and a checkout without them is valid.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

from pipeline.paths import ROOT

DOCS_DIR = ROOT / "pipeline" / "docs"
ACTIVE_DOCS = sorted(p for p in DOCS_DIR.glob("*.md"))
TRACKED_ROOTS = ("pipeline/", "scripts/", "clean/", "tests/", "legacy-pipeline/")
TRACKED_FILES = ("AGENTS.md", "README.md", "other_data.md")
PLACEHOLDER = re.compile(r"[<>*{}…$]|\.\.\.")  # a pattern, not one file: `pipeline/results/<experiment>/`
HEADING = re.compile(r"^#{1,6}\s+(.*?)\s*$", re.M)
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
BACKTICKED = re.compile(r"`([^`\n]+)`")
COMMIT = re.compile(r"[0-9a-f]{7,12}")
WORKTREE = re.compile(r"(?:/home/[A-Za-z0-9_.-]+/|\.\./)mass-spec-(?!swarm\b)[A-Za-z0-9][A-Za-z0-9_.-]*")
GRAVEYARD_KEYS = {"id", "date", "track", "idea", "verdict", "evidence", "why_failed", "rule", "ref"}
OTHER_TEAMS_REPORTS = {"public-parent-evidence-rank1-29nov", "public-frigid-denovo-merge-29nov"}  # dead ends that public notebooks reported


def _is_commit(token: str) -> bool:
    return bool(COMMIT.fullmatch(token)) and any(c.isdigit() for c in token) and any(c in "abcdef" for c in token)


def _git_has_commit(token: str) -> bool | None:
    """True or False when git can answer, None when this is not a git checkout."""
    try:
        inside = subprocess.run(["git", "--no-optional-locks", "-C", str(ROOT), "rev-parse", "--git-dir"], capture_output=True, text=True)
    except OSError:
        return None
    if inside.returncode != 0:
        return None
    res = subprocess.run(["git", "--no-optional-locks", "-C", str(ROOT), "cat-file", "-e", f"{token}^{{commit}}"], capture_output=True, text=True)
    return res.returncode == 0


def heading_anchors(text: str) -> set[str]:
    """The anchors of a Markdown page's headings, as GitHub makes them: lower case, punctuation dropped, spaces to
    hyphens (`## 9. How to run` gives `9-how-to-run`)."""
    return {re.sub(r"[^\w\- ]", "", h.replace("`", "").lower()).replace(" ", "-") for h in HEADING.findall(text)}


def problems(doc: Path, root: Path = ROOT) -> list[str]:
    """Every reference in `doc` that does not hold, as one line each."""
    text = doc.read_text(encoding="utf-8")
    out: list[str] = []
    for target in LINK.findall(text):
        if re.match(r"[a-z][a-z0-9+.-]*:", target):
            continue  # a web address or a file:// address
        file_part, _, anchor = target.partition("#")
        path = (doc.parent / file_part).resolve() if file_part else doc
        if not path.exists():
            out.append(f"link to a missing file: ({target})")
        elif anchor and path.suffix == ".md" and anchor not in heading_anchors(path.read_text(encoding="utf-8")):
            out.append(f"link to a heading that the page does not have: ({target})")
    for token in BACKTICKED.findall(text):
        token = token.strip()
        if _is_commit(token):
            if _git_has_commit(token) is False:
                out.append(f"commit not in this repository: `{token}`")
            continue
        for word in token.split():  # a path alone, or each word of a command
            word = word.strip("\"'()[],;")
            if WORKTREE.search(word) or PLACEHOLDER.search(word):
                continue  # a worktree is reported below; a pattern with a placeholder names no one file
            path_part = re.sub(r"(:\d+(-\d+)?)$", "", word.split("#", 1)[0]).rstrip(".,;:")
            if path_part in TRACKED_FILES or path_part.startswith(TRACKED_ROOTS):
                if not (root / path_part).exists():
                    out.append(f"path not in the repository: `{path_part}`")
    for match in sorted(set(WORKTREE.findall(text))):
        if match.rsplit("mass-spec-", 1)[1].isupper():
            continue  # `../mass-spec-NAME` is the naming pattern, not a worktree
        out.append(f"cites a sibling worktree, which is removed when its work ends: {match}")
    return sorted(set(out), key=out.index)


@pytest.mark.parametrize("doc", ACTIVE_DOCS, ids=lambda p: p.name)
def test_active_document_names_only_things_that_exist(doc: Path):
    found = problems(doc)
    assert not found, f"{doc.relative_to(ROOT)}:\n  " + "\n  ".join(found)


def test_the_check_finds_each_kind_of_bad_reference(tmp_path: Path):
    doc = tmp_path / "doc.md"
    doc.write_text(
        "# A page\n\n## 2. How sure we are: `grades`\n\n"
        "See [the page](missing/page.md) and [the web](https://example.org/x), [here](#2-how-sure-we-are-grades) and [there](#no-such-heading).\n"
        "Read `pipeline/evaluation/judge.py` and `pipeline/no_such_module.py` and `scripts/<name>.sh`.\n"
        "Run `.venv/bin/python -I pipeline/paths.py` and `.venv/bin/python -I pipeline/no_such_tool.py --out pipeline/results/<experiment>`.\n"
        "The numbers are in `/home/dean/mass-spec-exp-old/build/summary.md` and in ../mass-spec-exp-other/notes.\n"
        "A worktree is `../mass-spec-NAME`. State is in `/home/dean/mass-spec-swarm/runs.jsonl`. Built inputs: `build/dev04_cube/manifest.json`.\n"
        "Commit `0123abc` is not one, and `59127707` is a submission, not a commit.\n",
        encoding="utf-8",
    )
    found = problems(doc)
    assert "link to a missing file: (missing/page.md)" in found
    assert "link to a heading that the page does not have: (#no-such-heading)" in found
    assert "path not in the repository: `pipeline/no_such_module.py`" in found
    assert "path not in the repository: `pipeline/no_such_tool.py`" in found  # a path inside a command is checked too
    assert sum("sibling worktree" in f for f in found) == 2
    allowed = ("judge.py", "paths.py", "example.org", "swarm", "<name>", "<experiment>", "NAME", "build/dev04_cube", "59127707", "2-how-sure")
    assert not any(a in f for a in allowed for f in found)
    if _git_has_commit("0123abc") is False:
        assert "commit not in this repository: `0123abc`" in found
        assert len(found) == 7
    else:
        assert len(found) == 6
    assert heading_anchors("## 9. How to run and judge an experiment\n### 4.1 The weakness map\n") == {"9-how-to-run-and-judge-an-experiment", "41-the-weakness-map"}


def test_graveyard_entries_point_at_records_that_exist():
    lines = [ln for ln in (DOCS_DIR / "graveyard.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    entries = [json.loads(ln) for ln in lines]
    ids = [e["id"] for e in entries]
    assert len(ids) == len(set(ids)), "duplicate ids in graveyard.jsonl"
    for e in entries:
        assert GRAVEYARD_KEYS <= set(e), f"{e.get('id')}: missing {sorted(GRAVEYARD_KEYS - set(e))}"
        assert (ROOT / e["ref"]).exists(), f"{e['id']}: ref {e['ref']!r} is not in the repository"
        if e["id"] not in OTHER_TEAMS_REPORTS:  # another team's report has no record of ours: the roadmap's section 5 is its only home
            assert e["ref"] != "pipeline/docs/three_track_roadmap.md", f"{e['id']}: the roadmap cites the graveyard, so the graveyard must cite a record, not the roadmap"


def test_docs_readme_links_every_active_document():
    readme = (DOCS_DIR / "README.md").read_text(encoding="utf-8")
    linked = {t.split("#", 1)[0] for t in LINK.findall(readme)}
    for doc in ACTIVE_DOCS:
        if doc.name != "README.md":
            assert doc.name in linked, f"pipeline/docs/README.md does not link {doc.name}"
    assert "graveyard.jsonl" in linked
