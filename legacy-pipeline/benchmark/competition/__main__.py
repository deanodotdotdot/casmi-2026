"""CLI: python -m benchmark.competition --help."""
import argparse
import json


def main(argv=None):
    ap = argparse.ArgumentParser(description='Frozen raw-spectrum competition panels and final-SMILES judge')
    sub = ap.add_subparsers(dest='command', required=True)
    split = sub.add_parser('freeze-split', help='freeze source/family and metric-alias grouped membership before fitting')
    for name in ('records', 'output'):
        split.add_argument('--' + name, required=True)
    split.add_argument('--source-history')
    split.add_argument('--mode', choices=('source', 'family', 'joint'), default='joint')
    split.add_argument('--seed', type=int, default=0)
    split.add_argument('--fractions', default='[0.7,0.2,0.1]')
    enroll = sub.add_parser('enroll-dev', help='enroll explicitly selected non-final measured train spectra')
    enroll.add_argument('--input-root', required=True)
    enroll.add_argument('--selection', required=True)
    enroll.add_argument('--output', required=True)
    build = sub.add_parser('build-panel', help='freeze physically permitted raw inputs and separate judge labels')
    for name in ('enrollment', 'raw-source', 'library', 'pool', 'alias-map', 'exclude-ids', 'output'):
        build.add_argument('--' + name, required=True)
    build.add_argument('--split')
    build.add_argument('--cohort')
    build.add_argument('--side-pool', action='append', default=[])
    build.add_argument('--scope', default='{}', help='JSON object: library_sources and/or pool_window_ppm')
    predict = sub.add_parser('predict', help='run existing raw-serving retrieval or class3 generation')
    for name in ('serving', 'output', 'method'):
        predict.add_argument('--' + name, required=True)
    for name in ('checkpoint', 'glacier', 'merge-params'):
        predict.add_argument('--' + name)
    predict.add_argument('--training-receipt', action='append', default=[])
    predict.add_argument('--processes', type=int, default=4)
    predict.add_argument('--threads', type=int, default=4)
    predict.add_argument('--candidate-tiers', help='simple retrieval scope; merge methods must match registered tiers')
    judge = sub.add_parser('judge', help='compare full ranked lists on the complete frozen denominator')
    for name in ('judge', 'candidate', 'baseline', 'output'):
        judge.add_argument('--' + name, required=True)
    judge.add_argument('--bootstrap', type=int, default=2000)
    judge.add_argument('--seed', type=int, default=0)
    imp = sub.add_parser('import-submission', help='bind external ranked SMILES; explicitly unverified serving provenance')
    for name in ('serving', 'submission', 'output', 'method'):
        imp.add_argument('--' + name, required=True)
    predict.add_argument('--policy')
    predict.add_argument('--policy-role', choices=('candidate', 'baseline'))
    judge.add_argument('--policy')
    recipe = sub.add_parser('recipe', help='generate a current-checkout bounded development graph through decision')
    recipe.add_argument('--output', required=True)
    recipe.add_argument('--name', default='competition-decisions-replay')
    policy = sub.add_parser('freeze-policy', help='bind specification, panels and planned method bytes before prediction')
    for name in ('spec', 'bindings', 'output', 'comparison', 'base-revision'):
        policy.add_argument('--' + name, required=True)
    policy.add_argument('--evidence-mode', default='prospective-development', choices=('prospective-development', 'retrospective-calibration', 'prospective-confirmation'))
    decision = sub.add_parser('decide', help='validate complete paired evidence and apply frozen policy')
    for name in ('policy', 'records', 'output'):
        decision.add_argument('--' + name, required=True)
    decision.add_argument('--confirmation')
    replay = sub.add_parser('replay', help='import history or rescore retained DEV-only ranked lists')
    for name in ('registry', 'input-root', 'output'):
        replay.add_argument('--' + name, required=True)
    replay.add_argument('--intervention', help='omit to import the complete registry without rescoring')
    design = sub.add_parser('freeze-confirmation', help='reserve one candidate and new cohort before labels are opened')
    for name in ('policy', 'inventory', 'output'):
        design.add_argument('--' + name, required=True)
    read = sub.add_parser('confirm', help='consume a reserved one-candidate new-cohort read')
    for name in ('design', 'records', 'output'):
        read.add_argument('--' + name, required=True)
    args = ap.parse_args(argv)
    if args.command == 'freeze-split':
        from .splits import freeze
        result = freeze(args.records, args.output, mode=args.mode, seed=args.seed, fractions=json.loads(args.fractions), source_history=args.source_history)
    elif args.command == 'enroll-dev':
        from .panels import enroll_existing
        result = enroll_existing(args.input_root, args.selection, args.output)
    elif args.command == 'build-panel':
        from .panels import build_panel
        result = build_panel(args.enrollment, args.raw_source, args.library, args.pool, args.alias_map,
                             args.exclude_ids, args.output, scope=json.loads(args.scope), side_pools=args.side_pool, split=args.split, cohort=args.cohort)
    elif args.command == 'predict':
        from .serving import predict as run
        result = run(args.serving, args.output, args.method, checkpoint=args.checkpoint, glacier=args.glacier,
                     merge_params=args.merge_params, processes=args.processes, threads=args.threads,
                     candidate_tiers=args.candidate_tiers, training_receipts=args.training_receipt, policy=args.policy, policy_role=args.policy_role)
    elif args.command == 'judge':
        from .judge import evaluate
        result = evaluate(args.judge, args.candidate, args.baseline, args.output, bootstrap=args.bootstrap, seed=args.seed, policy=args.policy)
    elif args.command == 'recipe':
        from .recipes import generate
        result = generate(args.output, name=args.name)
    elif args.command == 'freeze-policy':
        from pathlib import Path
        from .decisions import freeze_policy
        bindings = json.loads(Path(args.bindings).read_text())
        result = freeze_policy(args.spec, bindings['cases'], bindings['methods'], args.output,
                               comparison=args.comparison, base_revision=args.base_revision, evidence_mode=args.evidence_mode)
    elif args.command == 'decide':
        from pathlib import Path
        from .decisions import decide
        result = decide(args.policy, json.loads(Path(args.records).read_text()), args.output, confirmation=args.confirmation)
    elif args.command == 'replay':
        from .replay import run
        result = run(args.registry, args.input_root, args.output, intervention=args.intervention)
    elif args.command == 'freeze-confirmation':
        from .confirmation import freeze_design
        result = freeze_design(args.policy, args.inventory, args.output)
    elif args.command == 'confirm':
        from pathlib import Path
        from .confirmation import read_once
        result = read_once(args.design, json.loads(Path(args.records).read_text()), args.output)
    else:
        from .judge import enroll_submission
        result = enroll_submission(args.serving, args.submission, args.output, args.method)
    print(json.dumps({k: v for k, v in result.items() if k in ('identity', 'case_id', 'paired', 'evidence', 'decision', 'development_selection', 'transfer_decision', 'target', 'name', 'status')}, indent=2))


if __name__ == '__main__':
    main()
