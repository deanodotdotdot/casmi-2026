"""Read-only, original-hash-checked path recovery; leaves stage producers unchanged.

Usage: python -I rankers/dn15_learned/recovered.py run coverage --arm matched_pairs
The former round10 worktree disappeared externally on 2026-11-07. Only pinned
files from its exact private recovery are redirected. Writes are forbidden.
"""
from __future__ import annotations
import builtins
import hashlib
import importlib
import io
import json
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
ORIGINAL=Path('/home/dean/mass-spec-c3-round10')
PRIVATE=ROOT/'build/dn15_learned/recovered_round10'


class Resolver:
    def __init__(self,original,private,pins,opener):
        self.original=Path(original)
        self.private=Path(private)
        self.pins=pins
        self.opener=opener
        self.checked=set()

    def resolve(self,file,mode='r'):
        if isinstance(file,int):return file
        p=Path(os.fsdecode(file))
        if not p.is_relative_to(self.original):return file
        if any(flag in mode for flag in 'wax+'):
            raise PermissionError('Historical recovery is read-only')
        if str(p) not in self.pins:
            raise PermissionError(f'Unpinned historical read: {p}')
        target=self.private/p.relative_to(self.original)
        if str(p) not in self.checked:
            h=hashlib.sha256()
            with self.opener(target,'rb') as stream:
                for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
            if h.hexdigest()!=self.pins[str(p)]:
                raise ValueError(f'Original historical hash mismatch: {p}')
            self.checked.add(str(p))
        return target


def install():
    pins=json.loads((ROOT/'results/dn15/learned/panel.json').read_text())['pins']
    original_open=builtins.open
    original_io_open=io.open
    resolver=Resolver(ORIGINAL,PRIVATE,pins,original_open)
    def opened(file,mode='r',*args,**kwargs):
        return original_open(resolver.resolve(file,mode),mode,*args,**kwargs)
    def io_opened(file,mode='r',*args,**kwargs):
        return original_io_open(resolver.resolve(file,mode),mode,*args,**kwargs)
    builtins.open=opened
    io.open=io_opened


# Spawn workers execute this script as __mp_main__, before importing their worker.
# Installing there preserves the same pinned source bytes and I/O mapping.
if __name__ in ('__main__','__mp_main__'):
    install()

if __name__=='__main__':
    stage=sys.argv.pop(1)
    if stage not in ('run','score','report','verify'):raise ValueError(stage)
    importlib.import_module('rankers.dn15_learned.'+stage).main()
