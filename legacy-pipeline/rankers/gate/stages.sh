#!/bin/sh
# The jobs of branch rankers-gate (results/rankers/gate/README.md, rules.md), each through rankers/gate/run.sh (the memory
# watchdog: 36 GB of python machine-wide, 5 s samples; TREE_GB the job's own limit: 8 for a light job, 36 for a heavy
# one, which runs only when nothing else heavy runs). One stage at a time:
#   sh build/rankers/gate/stages.sh <stage...>      (a copy of rankers/gate/stages.sh; run from the worktree's root)
# Edit rankers/gate/stages.sh only while no copy of it runs (sh reads a script as it goes).
set -eu
PY=".venv/bin/python -I"
T=12  # XGBoost's threads in the stacked runs: S1's and the current recipe's 12
CLEAN=build/rankers/regroup/dev_glacier_clean.txt
MODELS=build/rankers/gate/models
OUT=results/rankers/gate
P=combined3_regroup_top300_poolstruct           # the current recipe
G=${P}_gate                                       # fix 1's candidate
SP=spectral_top300                                # fix 2's spectral export
DROP="tier_b tier_factor pop pop_pmid pop_patent n_taxa s4_rank order_score ranker_score ranker_z window_margin"
mkdir -p $MODELS
heavy() { TREE_GB=36 sh rankers/gate/run.sh "$@"; }
light() { TREE_GB=8 sh rankers/gate/run.sh "$@"; }
export_out() { mv predict/rerank_model_$1.json predict/rerank_model_$1.xgb.json $MODELS/; }  # unadopted exports never ship in code.zip
for stage in "$@"; do
  case $stage in
    stack_gate) heavy stack_gate $PY rankers/stack.py --scorers frag2 glacier analogue poolstruct gate --keep-ids $CLEAN --top 300 --max-rounds 800 \
        --threads $T --retier-train resample --retier-weight-share 0.20 --label $G --export --oof-dir build/rankers/gate
        export_out $G ;;
    compare_gate) heavy compare_gate $PY rankers/scope.py compare --pair $G 300 $P 300 --model $G=$MODELS/rerank_model_$G.json \
        --oof $G=build/rankers/gate/oof_$G.parquet --oof $P=build/rankers/poolprior/oof_$P.parquet --keep-ids $CLEAN --no-rule --name compare_fix1 --out-dir $OUT ;;
    verdict_gate) light verdict_gate $PY rankers/frag3/verdict.py --compare $OUT/compare_fix1.json --pair "$G@top300 - $P@top300" --out $OUT/verdict_fix1.json ;;
    casmi_gate) light casmi_gate $PY rankers/casmidiag/read_casmi.py --models $G --model $G=$MODELS/rerank_model_$G.json --name gate_fix1_read \
        --log "fix 1 of branch rankers-gate: the gate columns' candidate ($G) read on the CASMI feature tables against S1's and poolstruct's served reads (results/rankers/gate/rules.md)" ;;
    stack_spectral) heavy stack_spectral $PY rankers/stack.py --scorers frag2 glacier analogue poolstruct --drop-features $DROP \
        --prior-file $OUT/prior_fit.json --keep-ids $CLEAN --top 300 --max-rounds 800 --threads $T --retier-eval resample --save-oof \
        --oof-dir build/rankers/gate --label $SP --export
        export_out $SP ;;
    curve_dev) heavy curve_dev $PY rankers/gate/curve.py dev --spectral $SP=$MODELS/rerank_model_$SP.json --tier2-oof build/rankers/gate/oof_margins_$SP.parquet ;;
    at_beta) light at_beta $PY rankers/gate/at_beta.py --source $MODELS/rerank_model_$SP.json --beta 0.3 --label ${SP}_prior ;;  # the rule's beta (rules.md)
    compare_spectral) heavy compare_spectral $PY rankers/scope.py compare --pair ${SP}_prior 300 $P 300 --model ${SP}_prior=$MODELS/rerank_model_${SP}_prior.json \
        --keep-ids $CLEAN --no-rule --name compare_fix2 --out-dir $OUT ;;
    verdict_spectral) light verdict_spectral $PY rankers/frag3/verdict.py --compare $OUT/compare_fix2.json --pair "${SP}_prior@top300 - $P@top300" --out $OUT/verdict_fix2.json ;;
    casmi_curve) light casmi_curve $PY rankers/gate/curve.py casmi --spectral $SP=$MODELS/rerank_model_$SP.json --name gate_curve \
        --log "fix 2 of branch rankers-gate: the spectral export's beta curve (score = margin + beta x the documentation prior) on the CASMI feature tables against poolstruct's served read; information, no beta chosen on it (results/rankers/gate/rules.md)" ;;
    casmi_spectral) light casmi_spectral $PY rankers/casmidiag/read_casmi.py --models ${SP}_prior --model ${SP}_prior=$MODELS/rerank_model_${SP}_prior.json --name gate_fix2_read \
        --log "fix 2 of branch rankers-gate: the spectral export at the rule's beta 0.3 (${SP}_prior) read on the CASMI feature tables against S1's and poolstruct's served reads (results/rankers/gate/rules.md)" ;;
    *) echo "unknown stage $stage" >&2; exit 1 ;;
  esac
done
