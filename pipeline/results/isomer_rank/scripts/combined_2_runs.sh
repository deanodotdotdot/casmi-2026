#!/usr/bin/env bash
# The runs behind branch exp-combined-2's reading (combined_2.md, sections 3 and 8). Run from this checkout.
#   combined_2_runs.sh set SET DATASET ...   one set through the stage beside the standard runs (pipeline_readings.py
#                                            --treatment-set, as annotated_refit_external.sh), library off
#   combined_2_runs.sh copy                  copy (never link) the other branches' recorded treatment runs into the tree
#   combined_2_runs.sh seed                  GNPS timsTOF stress: the records and the per-molecule table of the default
# Every other branch's build/ is read only. Writes build/evaluation_runs/branches/exp-combined-2/.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
DST=build/evaluation_runs/branches/exp-combined-2
C=/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined
R=/home/dean/mass-spec-exp-annotated-refit/build/evaluation_runs/branches/exp-annotated-refit
P=/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share
VENDOR_RUN=isomer_rank_ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable__set_nolib
STEPC_RUN=isomer_rank_ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable_refit_c__set_nolib
case "${1:?set, copy or seed}" in
  set)
    shift; SET=$1; shift
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    S="$(cat /home/dean/mass-spec-exp-combined/build/combined/stores.txt) /home/dean/mass-spec-exp-combined/build/glacier/cache/MH_35eV /home/dean/mass-spec-exp-annotated-refit/build/glacier/cache/MH_35eV"
    F=/home/dean/mass-spec-exp-ranker-ensemble/build/ranker_ensemble/cosines_full
    .venv/bin/python -I -u pipeline/results/evaluation/scripts/pipeline_readings.py --reuse /home/dean/mass-spec/build/evaluation_runs \
      --datasets "$@" --processes ${PROCESSES:-6} --cosines /home/dean/mass-spec/build/evaluation_cosines/sim67 --treatment-set "$SET" \
      --treatment-cosines /home/dean/mass-spec/build/evaluation_cosines/sim67 $F/sim50 $F/final30 --simulations $S
    ;;
  copy)  # before the last `set` run of each dataset, so that its per-molecule table holds them
    for ds in timsbench_plant_standards enveda_natural_products casmi2017 casmi2022_transfer public_natural_products; do
      for src in $C/$ds/up_to_3_spectra/isomer_rank_*__set_nolib $R/$ds/up_to_3_spectra/isomer_rank_*npflag_obtainable_refit_c__set_nolib; do
        [ -d "$src" ] || continue
        n=$(basename "$src")
        [ "$n" = "$VENDOR_RUN" ] || [ "$n" = "$STEPC_RUN" ] && continue  # run here
        [ -e "$DST/$ds/up_to_3_spectra/$n/ranked.parquet" ] && continue
        mkdir -p "$DST/$ds/up_to_3_spectra/$n"
        cp "$src/ranked.parquet" "$src/molecules.parquet" "$src/record.json" "$DST/$ds/up_to_3_spectra/$n/"
        echo "copied $ds $n"
      done
    done
    ;;
  seed)
    for pair in "$P gnps_timstof_stress"; do  # Public natural products: run here since the follow-up (combined_2.md, section 8)
      set -- $pair; src=$1/$2/up_to_3_spectra; out=$DST/$2/up_to_3_spectra
      mkdir -p "$out"
      cp "$src/reading.json" "$src/hide.json" "$src/per_molecule.parquet" "$out/"
      (cd "$src" && for r in */record.json; do mkdir -p "$OLDPWD/$out/$(dirname "$r")"; cp "$r" "$OLDPWD/$out/$r"; done)
    done
    ;;
esac
