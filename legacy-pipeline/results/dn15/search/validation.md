# Full-suite validation

Source commit `6ca79c583f9f6d0a1a302f29268a9bc75e112f6d`; one full run, default
pytest temporary directories, CPUs12–14 and inherited OMP_NUM_THREADS=3.

```text
1 failed, 1071 passed, 26 skipped, 11 warnings, 2 errors in 160.44s (0:02:40)
```

All16 owned search tests pass, including all three deterministic mechanisms,
answer-blind schema, actual crossover, formula/mass invariants, scorer parity,
exact-input reuse, corruption rejection, and positive-identity recomputation.

The single failure is the previously identified
`tests/test_lab_paths.py::test_prepare_is_reusable_and_thread_environment_changes_identity`.
Its initial environment already contains OMP_NUM_THREADS=3, so setting3 again
does not change the artifact identity. Manager fixture fix `f6413aa` is not applied
in this worker's tree. Shared tests and numerical settings remain unchanged.

The two collection errors are `tests/test_casmi2022.py` and
`tests/test_readers_convert.py`, both importing the absent MoNA raw archive
`data/mona_natural_products/MoNA-export-BEH_C18_2_1_mm_Natural_Products_Pos-msp.zip`.
POLICY permits `--continue-on-collection-errors` for this absence. No CASMI metric
was read. The suite was not rerun to hide either issue.

[validation.json](validation.json) records the exact command, all owned test names,
counts, private log/JUnit hashes and source/integrity evidence.
