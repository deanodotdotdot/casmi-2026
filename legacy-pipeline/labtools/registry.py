"""Local durable task claims and experiment history shared by all Git worktrees.

SQLite transactions fence claims and preserve every transition. No lease expires
automatically, no process is launched/killed, and completion never promotes a model.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import uuid

from .artifacts import canonical
from .paths import ROOT
from .startup import common_dir, safe_name
from .learning import matches, validate as validate_learning


def now():
    return datetime.now(timezone.utc).isoformat()


class Registry:
    def __init__(self, root=ROOT):
        self.path = common_dir(root) / 'lab/registry.sqlite3'

    @contextmanager
    def connection(self, write=False):
        if not write and not self.path.exists():
            yield None
            return
        if write:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(str(self.path) if write else self.path.as_uri() + '?mode=ro',
                             uri=not write, timeout=30, isolation_level=None)
        try:
            # Readers also need one snapshot across records and event history/export.
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            version = db.execute('PRAGMA user_version').fetchone()[0]
            # A rejected first import rolls back schema creation but can leave an empty SQLite file.
            if not write and version == 0 and not db.execute('SELECT 1 FROM sqlite_master LIMIT 1').fetchone():
                yield None
                db.execute('COMMIT')
                return
            if version not in (0, 1) or (not write and version != 1):
                raise ValueError('unsupported lab registry version')
            if write and version == 0:
                db.execute('CREATE TABLE records (kind TEXT, id TEXT, doc TEXT NOT NULL, PRIMARY KEY(kind,id))')
                db.execute('CREATE TABLE events (seq INTEGER PRIMARY KEY, kind TEXT, id TEXT, action TEXT, at TEXT, doc TEXT)')
                db.execute('CREATE INDEX history ON events(kind,id,seq)')
                db.execute('PRAGMA user_version=1')
            yield db
            db.execute('COMMIT')
        except BaseException:
            if db.in_transaction:
                db.execute('ROLLBACK')
            raise
        finally:
            db.close()

    @staticmethod
    def get(db, kind, key):
        row = db.execute('SELECT doc FROM records WHERE kind=? AND id=?', (kind, key)).fetchone() if db else None
        if row is None:
            raise ValueError(f'unknown {kind}: {key}')
        return json.loads(row[0])

    @staticmethod
    def save(db, kind, doc, action):
        doc['updated_at'] = now()
        value = canonical(doc).decode()
        db.execute('INSERT INTO records VALUES(?,?,?) ON CONFLICT(kind,id) DO UPDATE SET doc=excluded.doc',
                   (kind, doc['id'], value))
        db.execute('INSERT INTO events(kind,id,action,at,doc) VALUES(?,?,?,?,?)',
                   (kind, doc['id'], action, doc['updated_at'], value))
        return doc

    def show(self, kind, key):
        with self.connection() as db:
            doc = self.get(db, kind, key)
            events = db.execute('SELECT seq,action,at,doc FROM events WHERE kind=? AND id=? ORDER BY seq', (kind, key))
            return {**doc, 'history': [{'sequence': n, 'action': a, 'at': t, 'record': json.loads(v)} for n, a, t, v in events]}

    def list(self, kind, *, state=None, owner=None, search=None, learning=None):
        with self.connection() as db:
            rows = db.execute('SELECT id,doc FROM records WHERE kind=? ORDER BY id', (kind,)) if db else []
            result = []
            for key, raw in rows:
                doc = json.loads(raw)
                if state and doc['state'] != state:
                    continue
                if owner and doc.get('owner') != owner:
                    continue
                if not matches(doc, learning):
                    continue
                if search:
                    history = '\n'.join(v[0] for v in db.execute('SELECT doc FROM events WHERE kind=? AND id=?', (kind, key)))
                    if search.casefold() not in (raw + history).casefold():
                        continue
                result.append(doc)
            return result

    def export(self):
        with self.connection() as db:
            return {'format': 'lab-registry/v1',
                    'records': [{'kind': k, 'record': json.loads(v)} for k, v in db.execute('SELECT kind,doc FROM records ORDER BY kind,id')] if db else [],
                    'events': [{'sequence': n, 'kind': k, 'id': i, 'action': a, 'at': t, 'record': json.loads(v)}
                               for n, k, i, a, t, v in db.execute('SELECT * FROM events ORDER BY seq')] if db else []}

    def add_task(self, key, definition):
        safe_name(key)
        if not definition['stages'] or not definition['acceptance']:
            raise ValueError('queued tasks require affected stages and acceptance criteria')
        if any(not isinstance(v, str) or not v.strip() for v in definition['stages'] + definition['acceptance']):
            raise ValueError('stages and acceptance criteria must be nonempty strings')
        with self.connection(True) as db:
            if db.execute('SELECT 1 FROM records WHERE kind=? AND id=?', ('task', key)).fetchone():
                raise ValueError(f'task already exists: {key}')
            return self.save(db, 'task', {'id': key, 'state': 'queued', 'definition': definition,
                                         'owner': None, 'claim': None, 'attempt': 0, 'experiment_id': None,
                                         'created_at': now(), 'outcome': None, 'revisit': definition['revisit']}, 'added')

    @staticmethod
    def check_claim(task, token):
        if task['state'] != 'claimed' or not token or task['claim'] != token:
            raise ValueError('task claim is no longer current; inspect the task before continuing')

    def claim(self, key, owner):
        if not owner or not owner.strip():
            raise ValueError('claim owner is required')
        with self.connection(True) as db:
            task = self.get(db, 'task', key)
            if task['state'] != 'queued':
                raise ValueError(f'task is {task["state"]}, not queued')
            task.update(state='claimed', owner=owner, claim=uuid.uuid4().hex, attempt=task['attempt'] + 1)
            return self.save(db, 'task', task, 'claimed')

    def transition(self, key, action, reason, token=None):
        if not reason or not reason.strip():
            raise ValueError('a reason is required')
        with self.connection(True) as db:
            task = self.get(db, 'task', key)
            if action == 'release':
                self.check_claim(task, token)
                if task['experiment_id']:
                    exp = self.get(db, 'experiment', task['experiment_id'])
                    exp.update(state='abandoned', outcome=reason)
                    self.save(db, 'experiment', exp, 'claim released')
                task.update(state='queued', owner=None, claim=None, experiment_id=None)
            elif action == 'cancel' and task['state'] == 'queued':
                task.update(state='cancelled', outcome=reason)
            elif action == 'reopen' and task['state'] in ('completed', 'cancelled'):
                task.update(state='queued', owner=None, claim=None, experiment_id=None, outcome=None)
            else:
                raise ValueError(f'cannot {action} a {task["state"]} task')
            task['reason'] = reason
            return self.save(db, 'task', task, action)

    def reserve(self, name, owner, worktree, definition, task_id=None, token=None):
        with self.connection(True) as db:
            task = self.get(db, 'task', task_id) if task_id else None
            if task:
                self.check_claim(task, token)
                if task['owner'] != owner or definition != task['definition']:
                    raise ValueError('launch differs from the claimed assignment')
            existing = [json.loads(r[0]) for r in db.execute('SELECT doc FROM records WHERE kind="experiment"')]
            for exp in existing:
                if exp.get('worktree') == worktree or (exp.get('name') == name and exp['state'] != 'historical'):
                    if (exp['state'] in ('creating', 'active') and exp.get('name') == name and exp.get('task_id') == task_id
                            and exp.get('claim') == token and exp['owner'] == owner
                            and exp['worktree'] == worktree and exp['definition'] == definition):
                        return exp
                    raise ValueError('experiment name or worktree is already registered')
            if task and task['experiment_id']:
                raise ValueError('claim already has a worktree; resume it or release the claim explicitly')
            exp = {'id': uuid.uuid4().hex, 'name': name, 'owner': owner, 'worktree': worktree,
                   'branch': 'lab/' + name, 'definition': definition, 'task_id': task_id, 'claim': token,
                   'state': 'creating', 'created_at': now(), 'outcome': None, 'revisit': definition['revisit']}
            self.save(db, 'experiment', exp, 'launch reserved')
            if task:
                task['experiment_id'] = exp['id']
                self.save(db, 'task', task, 'launch reserved')
            return exp

    def validate(self, experiment_id, db=None):
        if db is None:
            with self.connection() as connection:
                if connection is None:
                    raise ValueError(f'unknown experiment: {experiment_id}')
                return self.validate(experiment_id, connection)
        exp = self.get(db, 'experiment', experiment_id)
        if exp['state'] not in ('creating', 'active'):
            raise ValueError(f'experiment is {exp["state"]}; it cannot start more work')
        if exp['task_id']:
            task = self.get(db, 'task', exp['task_id'])
            self.check_claim(task, exp['claim'])
            if task['experiment_id'] != exp['id']:
                raise ValueError('claim belongs to another experiment')
        return exp

    def activate(self, experiment_id):
        with self.connection(True) as db:
            exp = self.validate(experiment_id, db)
            if exp['state'] == 'active':
                return exp
            exp['state'] = 'active'
            return self.save(db, 'experiment', exp, 'worktree ready')

    def finish(self, experiment_id, result):
        with self.connection(True) as db:
            exp = self.get(db, 'experiment', experiment_id)
            if exp['state'] == 'completed' and exp.get('result') == result:
                return exp  # repair a local note after an interrupted completion
            exp = self.validate(experiment_id, db)
            exp.update(state='completed', outcome=result['outcome'], revisit=result['revisit'], result=result)
            self.save(db, 'experiment', exp, 'completed')
            if exp['task_id']:
                task = self.get(db, 'task', exp['task_id'])
                task.update(state='completed', outcome=result['outcome'], revisit=result['revisit'])
                if 'learning' in result:
                    task['learning'] = result['learning']
                self.save(db, 'task', task, 'completed')
            return exp

    def abandon(self, experiment_id, reason):
        if not reason or not reason.strip():
            raise ValueError('a reason is required')
        with self.connection(True) as db:
            exp = self.validate(experiment_id, db)
            if exp['task_id']:
                raise ValueError('release the task claim to abandon its experiment')
            exp.update(state='abandoned', outcome=reason)
            return self.save(db, 'experiment', exp, 'abandoned')

    def index_notes(self, root):
        """Snapshot committed four-field notes, without inferring success or claims."""
        from .startup import git
        import hashlib
        import subprocess
        revision = git(root, 'rev-parse', 'HEAD')
        paths = git(root, 'ls-tree', '-r', '--name-only', revision, '--', 'experiments').splitlines()
        count = 0
        with self.connection(True) as db:
            live = {json.loads(r[0]).get('name') for r in db.execute('SELECT doc FROM records WHERE kind="experiment"')
                    if json.loads(r[0]).get('state') != 'historical'}
            for relative in paths:
                if not relative.endswith('.md') or Path(relative).stem in live:
                    continue
                raw = subprocess.check_output(['git', '-C', str(root), 'show', f'{revision}:{relative}'])
                text = raw.decode()
                sections, current = {}, None
                for line in text.splitlines():
                    if line.startswith('## '):
                        current = line[3:].strip().casefold()
                        sections.setdefault(current, [])
                    elif current:
                        sections[current].append(line)
                if 'hypothesis' not in sections:
                    continue
                key = 'note:' + relative
                digest = hashlib.sha256(raw).hexdigest()
                learning_path = str(Path(relative).with_suffix('.learning.json'))
                learning, learning_source = {}, None
                if learning_path in paths:
                    learning_raw = subprocess.check_output(['git', '-C', str(root), 'show', f'{revision}:{learning_path}'])
                    learning = validate_learning(json.loads(learning_raw))
                    learning_source = {'path': learning_path, 'sha256': hashlib.sha256(learning_raw).hexdigest()}
                previous = db.execute('SELECT doc FROM records WHERE kind="experiment" AND id=?', (key,)).fetchone()
                if previous:
                    prior = json.loads(previous[0])
                    if prior['note']['sha256'] == digest and prior.get('learning_source') == learning_source:
                        continue
                field = lambda k: '\n'.join(sections.get(k, [])).strip()
                doc = {'id': key, 'name': Path(relative).stem, 'state': 'historical', 'owner': None,
                       'definition': {'hypothesis': field('hypothesis')}, 'outcome': field('outcome'),
                       'revisit': field('revisit when'), 'evidence_text': field('evidence'),
                       'learning': learning, 'learning_source': learning_source,
                       'note': {'path': relative, 'commit': revision, 'sha256': digest, 'text': text}}
                self.save(db, 'experiment', doc, 'committed note indexed')
                count += 1
        return {'indexed': count, 'registry': str(self.path)}


def validate_assignment(root=ROOT):
    from .control import assignment
    context = assignment(root)
    if context.get('experiment_id'):
        return Registry(root).validate(context['experiment_id'])
