"""Committed recipe selection and shared locations inherited by new worktrees."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import subprocess

from .artifacts import file_hash, identity, read_json
from .paths import ROOT

RECIPES = {'champion-inference': 'experiments/champion-pipeline.json',
           'champion-training': 'experiments/champion-training-pipeline.json',
           'representations': 'experiments/stage-representations.json'}


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()


def common_dir(root=ROOT):
    return Path(git(root, 'rev-parse', '--path-format=absolute', '--git-common-dir')).resolve()


def primary_root(root=ROOT):
    return Path(next(line[9:] for line in git(root, 'worktree', 'list', '--porcelain').splitlines()
                     if line.startswith('worktree '))).resolve()


def stores(root=ROOT, stage=None, representations=None):
    from .control import assignment
    inherited = assignment(root).get('stores', {})
    home = primary_root(root) / 'build/lab'
    result = {'stages': str(Path(stage or inherited.get('stages') or home / 'stage-store').resolve()),
              'representations': str(Path(representations or inherited.get('representations') or home / 'representation-objects').resolve())}
    a, b = map(Path, result.values())
    if a == b or a in b.parents or b in a.parents:
        raise ValueError('stage and representation stores must be separate directories')
    return result


def safe_name(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', value):
        raise ValueError('name must be a safe single path component (letters, digits, _ or -)')
    return value


def owned_paths(values):
    if not values:
        raise ValueError('at least one owned path is required')
    result = []
    for value in values:
        p = Path(value)
        if p.is_absolute() or '..' in p.parts or not p.parts or '.git' in p.parts:
            raise ValueError('owned paths must be relative repository files or directories')
        result.append(p.as_posix())
    return sorted(set(result))


def definition(name, hypothesis, owns, *, root=ROOT, base='HEAD', input_root=None,
               recipe=None, template=None, bundle=None, stage_store=None, representation_store=None,
               stages=(), acceptance=(), revisit='', learning=None):
    from .control import assignment
    from .learning import read as read_learning
    learning = read_learning(learning)
    safe_name(name)
    if not hypothesis or not hypothesis.strip():
        raise ValueError('a hypothesis is required')
    scope = owned_paths(owns)
    root = Path(root).resolve()
    revision = git(root, 'rev-parse', '--verify', f'{base}^{{commit}}')
    def committed(path):
        p = Path(path)
        if p.is_absolute() or '..' in p.parts:
            raise ValueError('template must be a committed repository-relative file')
        raw = subprocess.check_output(['git', '-C', str(root), 'show', f'{revision}:{p.as_posix()}'])
        return json.loads(raw), hashlib.sha256(raw).hexdigest()
    champion, champion_hash = committed('champion.json')
    selected = recipe or ('template' if template else 'champion-inference')
    if template and recipe:
        raise ValueError('choose a recipe or a committed template, not both')
    if selected == 'legacy':
        if bundle:
            raise ValueError('legacy experiments do not use stage bundles')
        config, template_hash = committed(champion['experiment']['path'])
        template_path = champion['experiment']['path']
    else:
        template_path = template or RECIPES.get(selected)
        if not template_path:
            raise ValueError(f'unknown staged recipe: {selected}')
        config, template_hash = committed(template_path)
        if config.get('version') != 1 or not any(k in config for k in ('recipe', 'stages', 'bundle')):
            raise ValueError('template must be a version 1 staged experiment')
    config = deepcopy(config)
    config['name'] = name
    bundle_record = None
    if 'bundle' in config or bundle:
        locator = bundle or config['bundle']
        expected = config.get('bundle_sha256') if bundle is None else None
        base = root / Path(template_path).parent
        if locator == 'champion-baseline':
            pointer, _ = committed('results/stages/bundles/published.json')
            locator, expected = pointer['manifest'], pointer['manifest_sha256']
            base = root  # the committed pointer is relative to the checkout
        path = Path(locator)
        path = (path if path.is_absolute() else base / path).resolve()
        digest = file_hash(path)
        if expected and digest != expected:
            raise ValueError('bundle manifest differs from its pinned identity')
        manifest = read_json(path)
        if (manifest.get('format') != 'baseline-bundle/v1'
                or manifest.get('id') != identity({k: v for k, v in manifest.items() if k != 'id'})
                or manifest.get('champion_id') != champion['id']):
            raise ValueError('bundle is invalid or belongs to a different champion')
        config.update(bundle=str(path), bundle_sha256=digest)
        bundle_record = {'path': str(path), 'sha256': digest, 'id': manifest['id']}
    inputs = Path(input_root or assignment(root).get('input_root') or primary_root(root)).resolve()
    if not inputs.is_dir():
        raise ValueError('input root must be an existing directory')
    return {'hypothesis': hypothesis.strip(), 'owns': scope, 'stages': list(stages or ()),
            'acceptance': list(acceptance or ()), 'revisit': revisit, 'base_commit': revision,
            **({'learning': learning} if learning else {}),
            'input_root': str(inputs), 'stores': stores(root, stage_store, representation_store),
            'recipe': selected, 'template': {'path': template_path, 'sha256': template_hash},
            'bundle': bundle_record, 'config': config,
            'champion': {'id': champion['id'], 'method': champion['method'], 'sha256': champion_hash,
                         'code_revision': champion['code']['git_commit']}}
