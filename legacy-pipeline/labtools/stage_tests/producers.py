"""Tiny repository-source producers used to exercise the extension API."""
from pathlib import Path
import time


def transform(request):
    p = request['parameters']
    if p.get('fail'):
        raise ValueError('intentional producer failure')
    time.sleep(p.get('delay', 0))
    content = Path(request['inputs']['value']).read_text()
    Path(request['outputs']['value']).write_text(content + p.get('append', ''))


def mutate_input(request):
    Path(request['inputs']['value']).write_text('changed')
    Path(request['outputs']['value']).write_text('output')


def empty_directory(request):
    Path(request['outputs']['value']).mkdir()
