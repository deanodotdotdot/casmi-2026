"""Named local graph builders; construction has no training or publication effects."""
from pathlib import Path


def resolve_experiment(path, doc, input_root=None):
    allowed = {'version', 'name', 'recipe', 'bundle', 'bundle_sha256', 'target', 'parameters', 'overrides'}
    if set(doc) - allowed or not {'version', 'name', 'recipe', 'bundle'} <= set(doc) or doc['version'] != 1:
        raise ValueError('invalid named recipe fields or version')
    if doc['recipe'] not in ('champion-inference', 'champion-training'):
        raise ValueError('unknown named recipe')
    from labtools.bundles import resolve, locate
    from .champion import build
    bundle = locate(doc['bundle'], relative_to=Path(path).resolve().parent)
    from labtools.artifacts import file_hash
    if doc.get('bundle_sha256') and file_hash(bundle) != doc['bundle_sha256']:
        raise ValueError('bundle manifest differs from the experiment pin')
    base = resolve(bundle, name=doc['name'], input_root=input_root)
    return build(base, training=doc['recipe'] == 'champion-training', parameters=doc.get('parameters', {}),
                 overrides=doc.get('overrides', {}), target=doc.get('target'))
