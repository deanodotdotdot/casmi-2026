"""Publish declared files under stable output names without modifying their sources."""
from pathlib import Path
import shutil


def run(request):
    if request['parameters']:
        raise ValueError('snapshot has no parameters')
    if request['inputs'].keys() != request['outputs'].keys():
        raise ValueError('snapshot inputs and outputs must have the same names')
    for name, path in request['inputs'].items():
        if not Path(path).is_file():
            raise ValueError('snapshot requires files')
        shutil.copyfile(path, request['outputs'][name])
