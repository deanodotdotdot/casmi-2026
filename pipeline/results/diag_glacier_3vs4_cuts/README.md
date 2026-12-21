# GLACIER 3-Cut vs 4-Cut Close-Isomer Diagnostic (`diag_glacier_3vs4_cuts`)

- **Branch:** `exp-w14-diag-glacier-4cut` (cut from `origin/main` at `9a1214e6`)
- **Status:** **Parked / withdrawn** before pilot run (`0` GPU CU, `0` enumeration runs, `0` CASMI reads, `0` `sealed_1_3` / `external_check` / `final_slice_t1` reads)
- **Pilot status:** Parked before any CPU pilot or scaling run was launched. Existing Wave 14 evaluation and submission work has priority.

## Reason for Parking

Astra withdrew the diagnostic request after locating prior negative evidence on deeper bond-cut enumeration:

1. `pipeline/results/isomer_rank/fragment_variants.md` (Nov 17 "one cut deeper" paired ranking test).
2. `legacy-pipeline/results/rankers/frag3/README.md` (showing fragment coverage rose without an identification gain).
3. `pipeline/results/pregate_pg04_glacier_audit/` (`PG-04`, which independently recommended against expanding the GLACIER bond-cleavage enumerator, finding that enumerator/proposer caps explain at most `3.10%` of isomer-specific intensity on `[M+H]+` and `0.20%` on `[M-H]-` held-out close isomers).

## Read-Only Provenance Check (Before Park)

Before the park notice arrived, only read-only schema and provenance checks were run on `/home/dean/mass-spec-exp-intensity-probes/build/intensity_probes/glacier_isomers` (`evaluation_pairs.parquet`, `evaluation_spectra.parquet`):

- Close-isomer pairs (`Tanimoto >= 0.5`): `840` pair-conditions (`835` unique molecule pairs; `907` unique molecules; `778` `gnps_timstof_stress` + `62` `public_natural_products`).
- Verified `100%` `[M+H]+`, `100%` dev folds `0–4`, and `0` overlap with `legacy-pipeline/benchmark/frozen/final_slice_t1.txt` (`keys` and `ids`).
- No edits were made to `/home/dean/mass-spec-exp-intensity-probes/`, and no 3-cut or 4-cut enumeration was executed.

## Remaining Open Question

The exact matched-budget 4-cut vs 3-cut peak-explanation comparison (true-only vs rival-only vs shared newly explained peaks, split by `m/z < 150` vs `>= 150`, peak height tier, and replicate confirmation) on held-out dev-fold protonated close-isomer pairs remains a narrow open question if deeper-cut enumeration is ever revisited.
