# Exact-input reuse contract

7 November 2026, before any comparative arm read and before Q2/Q3 generation.
The manager reviewed the cache plan and required byte-identical ordered inputs.
`execute_cached.py` compares exact ASCII JSON bytes of query ID, measured mass,
the full ordered reference records (ranks, similarities, missing SMILES included),
and baseline candidate records. It does not sort the arrays or conflate signed
zero. Arm, RNG algorithm, budgets and all settings are constant within an execution
and covered by source pins. A targeted test rejects a signed-zero difference.

This wrapper is independently pinned for Q2/Q3. Q1's `run.py` and `search.py` are
unchanged; neither its source pin nor any completed checkpoint is reblessed.
Cached jobs retain output ordering and diagnostics, report their source checkpoint,
and record zero additional compute time. Each experiment reports physical and
logical jobs separately. This is exact reuse, not a chemistry, budget or numerical
change and not the eight-hour runtime fallback.
