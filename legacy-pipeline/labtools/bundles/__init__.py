"""Verified baseline bundles and short experiment recipes.

resolve() returns an ordinary lab stage graph. No special execution semantics are
needed after expansion, and replacing one stage preserves every other recipe key.
"""
from copy import deepcopy
from pathlib import Path
import json

from labtools.artifacts import file_hash, identity

ROOT = Path(__file__).resolve().parents[2]


def locate(name_or_manifest, relative_to=None):
    """Resolve the reviewed local baseline pointer or an explicit manifest path.

    The committed pointer names the manifest relative to the checkout, so every machine
    resolves it inside its own checkout (an absolute pointer is still accepted)."""
    if str(name_or_manifest) == 'champion-baseline':
        pointer = json.loads((ROOT / 'results/stages/bundles/published.json').read_text())
        path = Path(pointer['manifest'])
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file() or file_hash(path) != pointer['manifest_sha256']:
            raise ValueError('published baseline pointer is stale or missing; republish the bundle')
        return path.resolve()
    path = Path(name_or_manifest)
    if not path.is_absolute() and relative_to is not None:
        path = Path(relative_to) / path
    return path.resolve()


def asset_location(asset, manifest, input_root=None):
    """Where an asset's bytes are: bundled assets relative to the manifest's directory, external
    read-only sources relative to the input root (default this checkout). Absolute paths, as
    recorded by bundles published before 5 November 2026, are used as they are."""
    location = Path(asset['path'])
    if location.is_absolute():
        return location
    if '..' in location.parts:
        raise ValueError('bundle asset escapes its directory')
    if asset.get('storage') == 'external-read-only':
        return Path(input_root or ROOT).resolve() / location
    return Path(manifest).parent / location


def verify(manifest, input_root=None):
    path = locate(manifest)
    doc = json.loads(path.read_text())
    if doc.get('format') != 'baseline-bundle/v1':
        raise ValueError('unsupported baseline bundle format')
    payload = {k: v for k, v in doc.items() if k != 'id'}
    if doc.get('id') != identity(payload):
        raise ValueError('bundle manifest identity mismatch')
    for group, assets in doc['assets'].items():
        for name, asset in assets.items():
            location = asset_location(asset, path, input_root)
            if (not location.is_file() or location.stat().st_size != asset['bytes']
                    or file_hash(location) != asset['sha256']):
                raise ValueError(f'stale or missing bundle asset: {group}.{name}: {location}')
    return doc


def ref(stage, output, contract):
    return {'stage': stage, 'output': output, 'contract': contract}


def resolve(manifest, overrides=None, target=None, name=None, stages=None, input_root=None):
    """Verify all transitive asset bytes, then expand immutable sources into a DAG.

    Overrides either merge just parameters or explicitly replace a whole stage.
    Additional stages cannot collide with bundle stages. A replacement must preserve
    output names/contracts so existing consumers cannot silently change interfaces.
    """
    path = locate(manifest)
    doc = verify(path, input_root)
    graph = {}
    for group, assets in doc['assets'].items():
        inputs, outputs, hashes = {}, {}, {}
        for alias, asset in assets.items():
            source = asset_location(asset, path, input_root)
            inputs[alias] = {'file': str(source), 'contract': asset['contract']}
            outputs[alias] = {'path': alias + source.suffix, 'contract': asset['contract']}
            hashes[alias] = asset['sha256']
        graph[group] = {'producer': 'labtools.bundles.producers:verified_snapshot',
                        'parameters': {'sha256': hashes}, 'inputs': inputs, 'outputs': outputs}
    for stage, spec in (stages or {}).items():
        if stage in graph:
            raise ValueError(f'additional stage collides with bundle stage: {stage}; use an explicit replace override')
        graph[stage] = deepcopy(spec)
    for stage, override in (overrides or {}).items():
        if stage not in graph:
            raise ValueError(f'override names an unknown stage: {stage}')
        if set(override) == {'parameters'}:
            graph[stage]['parameters'] = {**graph[stage].get('parameters', {}), **deepcopy(override['parameters'])}
        elif set(override) == {'replace'}:
            old = {k: v['contract'] for k, v in graph[stage]['outputs'].items()}
            new = {k: v['contract'] for k, v in override['replace'].get('outputs', {}).items()}
            if old != new:
                raise ValueError(f'replacement changes output contracts: {stage}')
            graph[stage] = deepcopy(override['replace'])
        else:
            raise ValueError('an override must contain only parameters or only replace')
    return {'version': 1, 'name': name or 'bundle-experiment',
            'target': target or doc.get('target', 'model'), 'stages': graph}


def resolve_experiment(path, doc, input_root=None):
    allowed = {'version', 'name', 'bundle', 'bundle_sha256', 'overrides', 'target', 'stages'}
    if set(doc) - allowed or not {'version', 'name', 'bundle'} <= set(doc) or type(doc['version']) is not int or doc['version'] != 1:
        raise ValueError('invalid bundle experiment fields or version')
    bundle = locate(doc['bundle'], Path(path).resolve().parent)
    if doc.get('bundle_sha256') and file_hash(bundle) != doc['bundle_sha256']:
        raise ValueError('bundle manifest differs from the experiment pin')
    return resolve(bundle, overrides=doc.get('overrides'), target=doc.get('target'),
                   name=doc['name'], stages=doc.get('stages'), input_root=input_root)
