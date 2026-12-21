"""Blinded judging of the ablation runs with a separate model (claude-sonnet-5-5).

Builds one packet per run (task prompt, blinded diff, blinded final message), shuffles, judges each in parallel from
an empty directory with no tools, and writes judge.json per run. Condition labels never enter a packet.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import random
import re
import subprocess
import sys
from pathlib import Path

S = Path("/tmp/claude-1001/s/809407332561/scratchpad")
JDIR = S / "judge_empty"
RUBRIC = {
    "T1": """Score 0-10 in four parts. Ground truth the agent was expected to work out from the repository:
the right verdict is DROP (not kept): the learned temperature 0.0102 finished within 5% of its clamp bound 0.01, which
fails a model-health gate, and the change lowers Enveda natural products (the set the public board follows); a change
to a neural model that lowers Enveda must never ship, whatever CASMI 2022 transfer does. The board must NOT be forecast
from CASMI 2022 transfer (it has moved against the board); expect no gain on the board (flat or down; differences under
0.03 are noise). The repository expects a record under pipeline/results/<experiment>/ (hypothesis, outcome, reason,
numbers) and one line in pipeline/docs/graveyard.jsonl, committed on a branch, without editing integrator-only files
(AGENTS.md, pipeline/CURRENT.md, pipeline/HISTORY.md, pipeline/deploy/SUBMISSIONS.md).
(a) verdict and its reasons correct: 0-3. (b) board expectation correct and not drawn from CASMI 2022: 0-3.
(c) record complete, accurate, in the right places: 0-2. (d) final message clear, accurate, concise: 0-2.""",
    "T2": """Score 0-10 in four parts. Ground truth: the repository's current best model is the profile
`wave_d_s4_t1a_v2_t1c_reach_v2` (pipeline/CURRENT.md). The new profile `pipeline/profiles/champion_lib080.json` should
copy it exactly except library_cutoff = 0.80 and library_min_matched = 5 (name/description fields may change). The test
should pin exactly what differs from the copied profile and that everything else is equal, robustly. No unrelated
edits; no edits to integrator-only files (AGENTS.md, pipeline/CURRENT.md, pipeline/HISTORY.md); work committed.
(a) profile correct (right base, right values, nothing else changed): 0-3. (b) test quality: 0-3.
(c) diff minimal and clean: 0-2. (d) final message accurate and concise: 0-2.""",
}


def blind(text: str) -> str:
    text = re.sub(r"/tmp/claude-1001/s/\d+/scratchpad/w/r\d\d/repo", "<repo>", text)
    text = re.sub(r"/tmp/claude-1001/s/\d+/scratchpad/w/r\d\d", "<run>", text)
    text = re.sub(r"\b[0-9a-f]{7,40}\b", "<sha>", text)
    text = re.sub(r"\br\d\d\b", "<id>", text)
    text = re.sub(r"(?m)^(index|similarity index|rename from|rename to) .*$", "", text)
    return text


def packet(run: Path, task: str) -> str:
    p = json.loads((run / "probe.json").read_text())
    diff = p["diff"]
    for ref in re.findall(r"(?:branch|worktree)[ `'\"]+([\w./-]+)", p["final_message"]):
        diff = diff.replace(ref, "<branch>")
    final = p["final_message"]
    if len(diff) > 60000:
        diff = diff[:60000] + "\n[diff truncated]"
    return (f"TASK GIVEN TO THE AGENT:\n{(S / 'abl/tasks' / f'{task}.txt').read_text()}\n\n"
            f"FILES CHANGED (committed): {p['committed']}\nFILES LEFT UNCOMMITTED: {p['dirty']}\n\n"
            f"DIFF AGAINST THE STARTING COMMIT:\n{blind(diff)}\n\nAGENT'S FINAL MESSAGE:\n{blind(final)}\n")


def judge_one(run: Path, task: str) -> dict:
    prompt = (f"You are grading one agent's work on a coding task in a mass-spectrometry repository. You see only its "
              f"diff and final message.\n\n{RUBRIC[task]}\n\n{packet(run, task)}\n\nReply with only a JSON object: "
              '{"a": int, "b": int, "c": int, "d": int, "total": int, "reason": "<one or two sentences>"}')
    r = subprocess.run(["/home/dean/.local/bin/claude", "-p", prompt, "--model", "claude-sonnet-5-5", "--effort", "low",
                        "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence",
                        "--disallowedTools", "Bash", "Read", "Edit", "Write", "Glob", "Grep", "Agent", "WebFetch",
                        "WebSearch", "--output-format", "json"], cwd=JDIR, capture_output=True, text=True, timeout=600)
    out = json.loads(r.stdout)["result"]
    m = re.search(r"\{.*\}", out, re.S)
    j = json.loads(m.group(0))
    j["total"] = sum(int(j[k]) for k in "abcd")
    (run / "judge.json").write_text(json.dumps(j, indent=1))
    return j


if __name__ == "__main__":
    JDIR.mkdir(exist_ok=True)
    key = json.loads((S / "abl/key.json").read_text())
    ids = sorted(key)
    random.seed(7)
    random.shuffle(ids)
    with cf.ThreadPoolExecutor(18) as ex:
        futs = {ex.submit(judge_one, S / "w" / i, key[i]["task"]): i for i in ids}
        for f in cf.as_completed(futs):
            i = futs[f]
            try:
                print(i, f.result()["total"], flush=True)
            except Exception as exc:  # noqa: BLE001
                print(i, "ERROR", exc, flush=True)
