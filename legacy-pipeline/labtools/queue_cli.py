"""Queue/index command parsing, kept separate from execution and evaluation policy."""
from pathlib import Path
import json

from .paths import ROOT
from .registry import Registry
from .startup import RECIPES, definition
from .learning import FILTERS, context


def definition_options(parser, required=False):
    parser.add_argument('--hypothesis', required=required)
    parser.add_argument('--owns', action='append', required=required)
    parser.add_argument('--stage', dest='stages', action='append', required=required, help='affected stage; repeatable')
    parser.add_argument('--accept', dest='acceptance', action='append', required=required, help='acceptance criterion; repeatable')
    parser.add_argument('--revisit', help='condition for revisiting the hypothesis')
    parser.add_argument('--learning', type=Path, help='optional JSON with mechanism/scope tags, related work and changes')
    parser.add_argument('--base')
    parser.add_argument('--input-root', type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--recipe', choices=[*RECIPES, 'legacy'], help='default champion-inference')
    selection.add_argument('--template', help='committed repository-relative staged config')
    parser.add_argument('--bundle', help='explicit baseline manifest, or champion-baseline')
    parser.add_argument('--store', dest='stage_store', type=Path, help='shared stage store; inherits assignment/primary checkout')
    parser.add_argument('--representation-store', type=Path, help='shared molecular object store')


def options(args):
    return {k: getattr(args, k) for k in ('base', 'input_root', 'recipe', 'template', 'bundle', 'stage_store',
                                         'representation_store', 'stages', 'acceptance', 'revisit', 'learning')}


def add_parsers(sub):
    tasks = sub.add_parser('tasks', help='durable backlog, exclusive claims and preserved task history')
    commands = tasks.add_subparsers(dest='operation', required=True)
    add = commands.add_parser('add', help='enqueue a pinned experiment definition')
    add.add_argument('id'); definition_options(add, required=True)
    claim = commands.add_parser('claim', help='claim a queued task atomically')
    claim.add_argument('id'); claim.add_argument('--owner', required=True)
    for name in ('release', 'cancel', 'reopen'):
        p = commands.add_parser(name)
        p.add_argument('id'); p.add_argument('--reason', required=True)
        if name == 'release':
            p.add_argument('--claim', required=True)
    experiments = sub.add_parser('experiments', help='search experiment outcomes, evidence and historical notes')
    exp_commands = experiments.add_subparsers(dest='operation', required=True)
    exp_commands.add_parser('index', help='index committed experiment notes; never infer historical completion')
    abandon = exp_commands.add_parser('abandon', help='close an unfinished direct assignment without deleting its evidence')
    abandon.add_argument('id'); abandon.add_argument('--reason', required=True)
    for commands in (commands, exp_commands):
        listing = commands.add_parser('list')
        for name in ('state', 'owner', 'search'):
            listing.add_argument('--' + name)
        for flag in FILTERS:
            listing.add_argument('--' + flag, action='append', help='exact case-insensitive learning tag; repeat for AND')
        listing.add_argument('--json', action='store_true')
        show = commands.add_parser('show'); show.add_argument('id')
        commands.add_parser('export', help='export the complete registry including transition history as JSON')
    finish = sub.add_parser('finish', help='record outcome/evidence and close this worktree assignment and claim')
    finish.add_argument('--outcome', required=True)
    finish.add_argument('--revisit', required=True)
    finish.add_argument('--evidence', action='append', default=[], help='existing artifact file to hash; repeatable')
    finish.add_argument('--commit', default='HEAD', help='result code commit, default HEAD')


def run(args):
    if args.command == 'finish':
        from .control import finish_experiment
        result = finish_experiment(args.outcome, args.revisit, args.evidence, args.commit)
    else:
        registry = Registry()
        kind = 'task' if args.command == 'tasks' else 'experiment'
        if args.operation == 'add':
            kw = options(args); kw['base'] = kw['base'] or 'HEAD'; kw['revisit'] = kw['revisit'] or ''
            result = registry.add_task(args.id, definition(args.id, args.hypothesis, args.owns, **kw))
        elif args.operation == 'claim':
            result = registry.claim(args.id, args.owner)
        elif args.operation == 'abandon':
            result = registry.abandon(args.id, args.reason)
        elif args.operation in ('release', 'cancel', 'reopen'):
            result = registry.transition(args.id, args.operation, args.reason, getattr(args, 'claim', None))
        elif args.operation == 'show':
            result = registry.show(kind, args.id)
        elif args.operation == 'export':
            result = registry.export()
        elif args.operation == 'index':
            result = registry.index_notes(ROOT)
        else:
            filters = {field: getattr(args, flag) for flag, field in FILTERS.items()}
            result = registry.list(kind, state=args.state, owner=args.owner, search=args.search, learning=filters)
            if not args.json:
                for row in result:
                    print(f"{row['id']} [{row['state']}] owner={row.get('owner') or '-'}: "
                          f"{row['definition']['hypothesis']}")
                    if row.get('outcome'):
                        print('  Outcome:', row['outcome'])
                    for field, values in context(row).items():
                        print(f"  {field}: {', '.join(values) if isinstance(values, list) else values}")
                    if row.get('revisit'):
                        print('  Revisit:', row['revisit'])
                if not result:
                    print('No matching records.')
                return
    print(json.dumps(result, indent=2))
