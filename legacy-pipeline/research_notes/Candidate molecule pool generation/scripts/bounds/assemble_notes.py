"""Assemble the research notes: notes_template.md with every <<TABLE:heading prefix>> replaced by the rendered block of
out/notes_tables.md whose heading starts with that prefix.  Writes the notes file given as argv[1]."""
import sys, re
from pathlib import Path
W = Path('/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/bounds')
blocks = {}
cur = None
for line in (W / 'out' / 'notes_tables.md').read_text().splitlines():
    if line.startswith('#### '):
        cur = line[5:]
        blocks[cur] = [line]
    elif cur is not None:
        blocks[cur].append(line)
tpl = (W / 'notes_template.md').read_text()
def rep(m):
    pre = m.group(1)
    hits = [k for k in blocks if k.startswith(pre)]
    if len(hits) != 1:
        raise SystemExit(f'placeholder {pre!r} matches {hits}')
    return '\n'.join(blocks[hits[0]]).rstrip() + '\n'
out = re.sub(r'<<TABLE:(.+?)>>', rep, tpl)
Path(sys.argv[1]).write_text(out)
print('wrote', sys.argv[1], len(out), 'bytes;', len(re.findall(r'<<TABLE:', tpl)), 'tables')
