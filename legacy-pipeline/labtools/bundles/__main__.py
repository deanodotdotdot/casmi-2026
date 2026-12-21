import argparse
import json
from pathlib import Path

from labtools.artifacts import atomic_json
from labtools.bundles import resolve, verify
from labtools.bundles.publish import DEFAULT_BINDINGS, ROOT, publish


def main():
    parser = argparse.ArgumentParser(description='Verified local champion baseline bundles')
    commands = parser.add_subparsers(dest='command', required=True)
    pub = commands.add_parser('publish')
    pub.add_argument('--input-root', required=True)
    pub.add_argument('--output-root', default=str(ROOT / 'build/lab/bundles'))
    pub.add_argument('--bindings', default=str(DEFAULT_BINDINGS))
    check = commands.add_parser('verify')
    check.add_argument('manifest')
    recipe = commands.add_parser('recipe')
    recipe.add_argument('manifest')
    recipe.add_argument('--output', required=True)
    recipe.add_argument('--name', default='bundle-experiment')
    recipe.add_argument('--target', default='model')
    recipe.add_argument('--overrides')
    args = parser.parse_args()
    if args.command == 'publish':
        print(publish(args.input_root, args.output_root, args.bindings))
    elif args.command == 'verify':
        doc = verify(args.manifest)
        print(json.dumps({'id': doc['id'], 'groups': len(doc['assets']), 'assets': sum(map(len, doc['assets'].values())), 'trust': doc['trust']}, indent=2))
    else:
        overrides = json.loads(Path(args.overrides).read_text()) if args.overrides else None
        atomic_json(args.output, resolve(args.manifest, overrides, args.target, args.name))
        print(args.output)


if __name__ == '__main__':
    main()
