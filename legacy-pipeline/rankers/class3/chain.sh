#!/bin/sh
# The class-3 branch's jobs in order (results/rankers/class3/README.md, "Pre-registered rules"), each stage alone under
# rankers/class3/run.sh (the memory watchdog). The heavy stages (dump, e2e_class3, e2e_other) run only when the machine is
# free of other heavy jobs (AGENTS.md); the others are light (under 8 GB). Usage: sh rankers/class3/chain.sh <stage>...
# Stages: dump tables fit rule read e2e_class3 skew3 e2e_other skew casmi oracle1 yields
set -eu
PY=".venv/bin/python -I"
LABEL=${LABEL:-c3}
R="sh rankers/class3/run.sh"
VARIANT=merge_rerank_combined3_regroup_top300_poolstruct_class3_$LABEL
E2E="$PY benchmark/baselines.py --methods $VARIANT --pool build/pool/pool.parquet --pool-tiers AB --label-suffix @poolAB_c3 --tiers 1 --processes 3 \
  --fragment-cache build/rankers/class3/fragments --key-cache build/rankers/class3/benchmark_key_cache.parquet"
for stage in "$@"; do
  case $stage in
    dump) $R dump $PY rankers/class3/dump.py --tiers 2 1 --conditions class3 class2 class1 --processes 4 --casmi ;;
    tables) for t in "2 class3" "2 class1" "1 class3" "1 class1"; do set -- $t
              $R table_t$1_$2 $PY rankers/class3/table.py --tier $1 --mask $2 --processes 6; done
            $R table_casmi $PY rankers/class3/table.py --casmi --processes 6 ;;
    fit) $R fit $PY rankers/class3/fit.py --label $LABEL ;;
    rule) $R rule $PY rankers/class3/rule.py --label $LABEL ;;
    read) $R read $PY rankers/class3/read.py --label $LABEL ;;
    links) $PY -c "import sys; sys.path.insert(0, '.'); from pathlib import Path; from rankers.scope import link_parts; \
print(link_parts(Path('build/merge/fragments'), Path('build/rankers/class3/fragments')))"
           test -f build/rankers/class3/benchmark_key_cache.parquet || cp build/benchmark/key_cache.parquet build/rankers/class3/benchmark_key_cache.parquet ;;
    e2e_class3) $R e2e_class3 $E2E --conditions class3 ;;
    skew3) $PY rankers/class3/skew.py --label $LABEL --method $VARIANT --suffix @poolAB_c3 --conditions class3 ;;
    e2e_other) $R e2e_other $E2E --conditions class1 class2 ;;
    skew) $PY rankers/class3/skew.py --label $LABEL --method $VARIANT --suffix @poolAB_c3 ;;
    casmi) $R read_casmi $PY rankers/class3/read_casmi.py --label $LABEL --log "the class-3 channel ($LABEL) on poolstruct's served CASMI lists, as information (results/rankers/class3/README.md)" ;;
    oracle1) $R oracle_t1 $PY rankers/class3/oracle.py --tier 1 --ids build/rankers/regroup/dev_all.txt && $PY rankers/class3/oracle_summary.py --tier 1 ;;
    yields) $PY rankers/class3/yields.py ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
  esac
done
