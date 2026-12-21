# Task queue and experiment history

Apply [POLICY.md](../../POLICY.md). Use the interpreter printed by `lab bootstrap`. This is a local queue shared
by the repository's Git worktrees; it records work, but does not launch agents or schedule compute.

## Define, claim and start

```sh
.venv/bin/python lab tasks add fragment-study \
  --hypothesis 'The proposed fragment feature improves paired development performance.' \
  --owns predict/scorers/fragment_study.py --owns tests/test_fragment_study.py \
  --stage features --stage fit --stage evaluate \
  --accept 'Pass scorer contracts and compare all required paired dev groups.' \
  --revisit 'When new spectra or a different representation are available.' \
  --recipe champion-training
.venv/bin/python lab tasks list --state queued
.venv/bin/python lab tasks claim fragment-study --owner fragment-agent
.venv/bin/python lab new fragment-study --task fragment-study --claim TOKEN_FROM_CLAIM
```

Claim returns JSON with a unique `claim` token. Exactly one caller can claim a queued task. A claim reserves one
experiment/worktree; the owner and definition come from the task. `lab new --task` accepts only name, path, task and
claim, so a worker cannot silently change the pinned assignment during launch. `--stage`, `--accept` and `--owns`
are repeatable. Affected stages are descriptive scope, not a filter on the graph; use a recipe target for execution.
Acceptance criteria are recorded for review, not automatically judged by task completion.

Both `tasks add` and direct `lab new NAME --owner OWNER --hypothesis TEXT --owns PATH` accept:

| Option | Meaning |
|---|---|
| `--recipe champion-inference` | Default: staged champion development comparison. |
| `--recipe champion-training` | Grouped training plus development comparison. |
| `--recipe representations` | Molecular request/fingerprint example; inspect and select the intended target. |
| `--template experiments/custom.json` | A staged config committed at the selected base. |
| `--recipe legacy` | Explicit opt-in to the old evaluator/scorer config. |
| `--base REV` | Commit for the worktree, recipe, policy and champion; default committed HEAD. |
| `--learning FILE` | Optional structured learning JSON; its contents are pinned in the definition and copied to the worktree. |
| `--bundle MANIFEST` | Baseline bundle override; startup records its absolute path, ID and SHA256. |
| `--input-root DIR` | Read-only inputs; inherits the parent assignment, otherwise the primary checkout. |
| `--store DIR` | Shared stage store; inherits the parent assignment, otherwise primary `build/lab/stage-store`. |
| `--representation-store DIR` | Shared molecular store; inherits the parent assignment, otherwise primary `build/lab/representation-objects`. |

Task definitions pin these choices when enqueued, including template bytes and bundle identity. Dirty template edits
are not copied. The two stores must be separate directories. Bundle resolution checks the recorded hash on every
plan/run, and planning verifies the bundle's artifacts. A changed baseline needs a new reviewed assignment; cancel
the old queued task with a reason and add a new task. Reopening retains the original pinned definition.

In the new worktree, follow [independent startup](../agents/independent.md), then:

```sh
/path/to/main/.venv/bin/python lab plan --experiment experiments/fragment-study.json
/path/to/main/.venv/bin/python lab run --experiment experiments/fragment-study.json
```

The assignment supplies inputs and both stores. Runs, logs and scratch caches remain private; completed artifacts
are published through locked stores for other worktrees. Explicit plan/run store flags override the assignment
for that invocation and are recorded in its plan. A stage's explicit `parameters.object_store` takes precedence
for that molecular producer; omit it to use the inherited store. Old artifact keys can become cold after runner
code changes; preserve their evidence rather than rewriting their hashes.

## Complete and retrieve evidence

Commit implementation/configuration changes first. From the assigned worktree:

```sh
/path/to/main/.venv/bin/python lab finish \
  --outcome 'No improvement; retain the champion.' \
  --revisit 'When more spectra become available.' \
  --evidence build/lab/fragment-study/pipeline-ID/run.json
```

Repeat `--evidence` for test reports, result objects and manifests. Finish records the selected code commit (HEAD
by default; `--commit` must be an ancestor), working source/configuration hashes, evidence paths/hashes/sizes,
outcome and revisit condition. It closes the experiment and its current task claim in one registry transaction,
then writes `experiments/NAME.md`, `experiments/NAME.result.json` and the local assignment state. Commit the concise
note/receipt afterward. Uncommitted source hashes describe the working tree; commit relevant source for reproduction.
Files themselves are not backed up by the registry. Completion is independent of passing acceptance or promotion.
Repeating the identical finish can repair local receipts after interruption; completed evidence cannot be replaced.

```sh
.venv/bin/python lab status
.venv/bin/python lab tasks show fragment-study
.venv/bin/python lab experiments list --search fragment --state completed
.venv/bin/python lab experiments show EXPERIMENT_ID
.venv/bin/python lab experiments index
.venv/bin/python lab experiments list --search 'No improvement'
```

Search is a case-insensitive substring over current records and earlier snapshots: hypotheses, owned paths,
stages, acceptance criteria, owners, claims, outcomes, evidence and revisit conditions. `list` also supports `--owner`
and `--json`. `show` includes the transition history. Status includes queued/claimed/completed tasks, existing
assignments, registered jobs and ownership overlaps, including claims awaiting a worktree.

`experiments index` imports four-part **committed** notes from the current HEAD as `historical` records. It retains
older versions, skips unchanged notes and live registry entries, ignores dirty edits, and does not infer completion,
acceptance or promotion. New experiments enter the index automatically at launch. Records remain searchable after
a worktree is removed; scientific artifacts must still be retained at their evidence locations.

## Structured learning

Use optional `experiments/NAME.learning.json` alongside the existing four-part note. This describes the scope of a
finding and helps the next manager retrieve it. It does not change candidate configuration or evaluation policy.
The [round workflow](experiment-rounds.md) explains how to use related findings in a discovery brief.

For example, a **proposed follow-up** to a seed-averaging experiment might supply:

```json
{
  "mechanisms": ["seed-averaging", "variance-estimation"],
  "populations": ["tier2", "refs-zero"],
  "regimes": ["quick-screen"],
  "related": ["gap-bag"],
  "prerequisites": ["more-training-lists"],
  "changes": "More independent training lists than the earlier experiment; verify this before launch."
}
```

All fields are optional. The five plural fields take lists of nonempty strings; `changes` is nonempty text
explaining what changed since related work or why a new diagnosis is needed. Unknown fields are rejected. Use
consistent descriptive tags; reuse existing ones where their meaning matches. `related` entries are experiment
names, registry IDs or repository-relative evidence paths for a reader to follow; they are not execution dependencies.
`prerequisites` names conditions that could justify revisiting; the note's free-text revisit condition explains them.
Tags are declarations, not proof of leakage hygiene or measurement comparability.

Pass `--learning FILE` to `tasks add` or direct `lab new` to snapshot initial context. Later changes to that input
file do not change an enqueued task. A claimed task cannot override it at launch. `lab new` copies the pinned
contents to `experiments/NAME.learning.json` and includes them in the assignment. Include that path in `--owns`
when the worker will refine it. A worker may also create the sidecar later if its ownership permits.

Before completion, refine the sidecar to describe what was actually studied. `lab finish` validates it and records
its contents in the immutable completion receipt; the source identity also hashes the file. An assignment that
started with nonempty metadata requires that file to remain present (an explicit `{}` clears the tags). Commit the sidecar
with the note and receipt. Do not rewrite completed scientific evidence to add tags.

```sh
.venv/bin/python lab experiments list --mechanism seed-averaging --population refs-zero
.venv/bin/python lab experiments list --regime quick-screen --related gap-bag
.venv/bin/python lab experiments list --prerequisite more-training-lists --json
```

The same filters work on `tasks list`. Tags match exactly, ignoring case; multiple flags, including repeated flags,
are ANDed. Filters use the latest recorded scope (final metadata after completion, otherwise proposed metadata).
Free-text `--search` still searches the whole record and earlier snapshots. Human output includes tags, related
work, changes and the revisit condition; JSON returns the complete record. Existing untagged records remain
available through full-text search and unfiltered listings.

`experiments index` reads committed sidecars beside historical notes, retaining their paths and hashes. A
metadata-only commit creates a new historical snapshot even when the note is unchanged; dirty metadata is ignored.
Earlier versions remain searchable with `--search`, while tag filters use the latest snapshot. As with notes,
indexing skips registered live/completed assignments: their metadata comes from launch and `lab finish`, not from
a later annotation of their receipts. In another clone, committed notes and sidecars can be indexed as historical
records without restoring the local task registry.

## Recover and reassign

Claims do not expire on a timer. Inspect the task and registered jobs before deciding whether to reassign:

```sh
.venv/bin/python lab tasks release fragment-study --claim CURRENT_TOKEN --reason 'Agent interrupted; reassigned.'
.venv/bin/python lab tasks claim fragment-study --owner replacement-agent
.venv/bin/python lab new fragment-study-retry --task fragment-study --claim NEW_TOKEN
```

Release marks the previous experiment abandoned, returns the task to queued, and retains the earlier attempt.
The previous token cannot release, launch or finish the new claim. Staged execution rechecks the claim between
stages and after a producer returns; already running subprocesses are not killed. Old worktree files remain intact.
Use a new experiment name for the next attempt. A crash during startup can instead be resumed with the **same**
`lab new` command and current claim; configuration edits in an incomplete launch are never overwritten.

Use `tasks cancel ID --reason TEXT` for queued work and `tasks reopen ID --reason TEXT` for completed/cancelled
work. Prior outcomes remain searchable. Direct experiments without a task can be closed unfinished with
`experiments abandon ID --reason TEXT`; task-backed experiments use claim release. These operations do not remove
branches, artifacts or worktrees. Old format-1 assignments retain their manual completion workflow.

## Storage and portability

The SQLite database lives at `<git-common-dir>/lab/registry.sqlite3`; `lab status --json` prints its resolved path.
Transactions serialize claim/lifecycle writes and preserve a full snapshot for each transition. Worktree deletion
does not delete this database. It is **local to this clone**, not a cross-machine queue or a Git-tracked backlog.

`lab tasks export` and `lab experiments export` both print the complete registry, including event history, as JSON
for inspection or archival. Export does not include artifact bytes and has no automatic restore/import command.
Retain committed experiment notes/results for portable evidence; back up the Git common directory with the local
repository if operational queue recovery is needed. There is no automatic claim expiry, retry scheduler or promotion.
