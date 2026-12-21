# Pre-evaluation implementation notes

2026-11-07T16:13:09.560767+00:00 — first single_cut generation completed; no comparative coverage reading yet.

1. Donor-provenance verification now checks the first N supplied-SMILES references and their exact original ranks. The pinned references include one key without a tier-A SMILES (XDMOKLUPESOCSR; 38 occurrences, two within top96). The existing channel and generator already skip it; a bound on original rank alone would incorrectly reject a later selected donor. No generation rule or result changed.
2. Conditional ranking now derives cache offsets from query-ID metadata, excludes non-DEV IDs, and loads only filtered DEV spectra. It reads no final answer table or final spectra. Numerical control parity remains mandatory.

Both corrections have synthetic regression tests. No failure-driven candidate replacement or result-dependent tuning occurred. The original DECISIONS and first-generation source manifest remain unchanged. RDKit 2026.03.3 is recorded in runtime_environment.json.
