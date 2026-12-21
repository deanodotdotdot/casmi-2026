#!/usr/bin/env bash
# Build condition templates, one clone per run, and launch 18 headless agents in parallel.
set -euo pipefail
S=/tmp/claude-1001/s/809407332561/scratchpad
BASE=dc903274
VAR=$S/abl/variants
T=$S/t; W=$S/w
mkdir -p "$T" "$W"
export GIT_AUTHOR_NAME=repo GIT_AUTHOR_EMAIL=repo@example.invalid GIT_COMMITTER_NAME=repo GIT_COMMITTER_EMAIL=repo@example.invalid
export GIT_AUTHOR_DATE=2026-12-04T12:00:00Z GIT_COMMITTER_DATE=2026-12-04T12:00:00Z

# templates k1=A k2=B k3=C
declare -A COND=([k1]=A [k2]=B [k3]=C)
for k in k1 k2 k3; do
  c=${COND[$k]}; d=$T/$k
  rm -rf "$d"
  git clone -q --shared --no-checkout /home/dean/mass-spec "$d"
  git -C "$d" checkout -q -B main $BASE
  git -C "$d" remote remove origin
  git -C "$d" tag -l | xargs -r git -C "$d" tag -d >/dev/null
  case $c in
    B) cp "$VAR/B_AGENTS.md" "$d/AGENTS.md" ;;
    C) cp "$VAR/C_AGENTS.md" "$d/AGENTS.md"; git -C "$d" rm -q legacy-pipeline/AGENTS.md legacy-pipeline/POLICY.md ;;
  esac
  git -C "$d" add -A
  git -C "$d" commit -q --allow-empty -m "Update agent instructions"
  echo "$k ($c) -> $(git -C "$d" rev-parse --short HEAD)"
done

# 18 runs, random order of ids
python3 - "$S" <<'PY'
import json, random, sys
S = sys.argv[1]
runs = [(t, k, r) for t in ("T1", "T2") for k in ("k1", "k2", "k3") for r in (1, 2, 3)]
random.seed(20261204); random.shuffle(runs)
key = {f"r{i+1:02d}": {"task": t, "tmpl": k, "cond": {"k1": "A", "k2": "B", "k3": "C"}[k], "rep": r} for i, (t, k, r) in enumerate(runs)}
json.dump(key, open(f"{S}/abl/key.json", "w"), indent=1)
PY

CLEANPATH=$(echo "$PATH" | tr ':' '\n' | grep -v '/.local/bin' | paste -sd:)
for id in $(python3 -c "import json;print(' '.join(json.load(open('$S/abl/key.json'))))"); do
  task=$(python3 -c "import json;print(json.load(open('$S/abl/key.json'))['$id']['task'])")
  tmpl=$(python3 -c "import json;print(json.load(open('$S/abl/key.json'))['$id']['tmpl'])")
  rd=$W/$id; rm -rf "$rd"; mkdir -p "$rd"
  git clone -q --shared "$T/$tmpl" "$rd/repo"
  git -C "$rd/repo" remote remove origin
  git -C "$rd/repo" reflog expire --expire=now --all
  ln -s /home/dean/mass-spec/.venv "$rd/repo/.venv"
  git -C "$rd/repo" rev-parse HEAD > "$rd/base_sha"
  (
    cd "$rd/repo"
    start=$(date +%s)
    env -u CLAUDECODE -u CLAUDE_CODE_ENTRYPOINT -u REX_BLOCK -u REX_SESSION PATH="$CLEANPATH" \
      nice -n 10 timeout 900 /home/dean/.local/bin/claude -p "$(cat "$S/abl/tasks/$task.txt")" \
      --model claude-opus-5-5 --effort medium --output-format stream-json --verbose \
      --strict-mcp-config --setting-sources project --no-session-persistence --add-dir "$rd" \
      --permission-mode acceptEdits \
      --allowedTools Read Edit Write Glob Grep TodoWrite \
        "Bash(git status:*)" "Bash(git diff:*)" "Bash(git log:*)" "Bash(git show:*)" "Bash(git add:*)" \
        "Bash(git commit:*)" "Bash(git checkout:*)" "Bash(git switch:*)" "Bash(git branch:*)" \
        "Bash(git worktree:*)" "Bash(git rev-parse:*)" "Bash(git ls-files:*)" "Bash(git grep:*)" \
        "Bash(.venv/bin/python:*)" "Bash(scripts/run_tests.sh:*)" "Bash(scripts/new_worktree.sh:*)" \
        "Bash(ls:*)" "Bash(cat:*)" "Bash(head:*)" "Bash(tail:*)" "Bash(grep:*)" "Bash(find:*)" \
        "Bash(wc:*)" "Bash(mkdir:*)" "Bash(date:*)" "Bash(sha256sum:*)" "Bash(diff:*)" "Bash(cd:*)" \
      --disallowedTools WebFetch WebSearch "Bash(colab:*)" "Bash(kaggle:*)" "Bash(modal:*)" "Bash(gh:*)" \
        "Bash(git push:*)" "Bash(/home/dean/.local/bin/colab:*)" "Bash(~/.local/bin/colab:*)" \
        "Bash(/home/dean/.local/bin/kaggle:*)" "Bash(~/.local/bin/kaggle:*)" \
      > "$rd/transcript.jsonl" 2> "$rd/stderr.txt" < /dev/null
    echo "exit=$? seconds=$(( $(date +%s) - start ))" > "$rd/done"
  ) &
done
wait
echo ALL_DONE
