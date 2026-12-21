"""Provenance tool (no scorer reads it): the text of the PDF behind predict/scorers/fragbde_params.json (Luo, "Bond
Dissociation Energies", CRC Handbook; https://wiki.ch.ic.ac.uk/images/5/54/CCbonddiss.pdf, sha256 3b770a26...) with the
standard library only: inflate each content stream and print its text-showing operators, one line per text line.
The PDF is untrusted data, parsed and never executed.

  python3 -I rankers/fragbde/luo_extract.py build/fragbde/external/icwiki/CCbonddiss.pdf > build/fragbde/luo.txt
"""
import re, sys, zlib
data = open(sys.argv[1], 'rb').read()
streams = []
for m in re.finditer(rb'stream\r?\n', data):
    start = m.end(); end = data.find(b'endstream', start)
    try:
        dec = zlib.decompressobj().decompress(data[start:end])
    except Exception:
        continue
    if b'TJ' in dec or b'Tj' in dec:
        streams.append(dec)
STR = rb'\((?:\\.|[^\\)])*\)'
op = re.compile(rb'(\[(?:' + STR + rb'|<[0-9A-Fa-f]*>|[^\]])*\])\s*TJ|(' + STR + rb')\s*(?:Tj|\')|(<[0-9A-Fa-f]+>)\s*Tj|(-?[\d.]+)\s+(-?[\d.]+)\s+(?:Td|TD)|(-?[\d.]+)\s+(-?[\d.]+)\s+Tm|T\*', re.S)
def unesc(s):
    s = s[1:-1]
    s = re.sub(rb'\\([0-7]{1,3})', lambda m: bytes([int(m.group(1), 8) & 255]), s)
    s = re.sub(rb'\\(.)', lambda m: {b'n': b' ', b'r': b'', b't': b' '}.get(m.group(1), m.group(1)), s, flags=re.S)
    return s.decode('latin-1')
HEX = {b'000E': '-', b'0002': '-', b'006E': '->'}
pages = []
for st in streams:
    lines, cur = [], ''
    for m in op.finditer(st):
        if m.group(1):
            parts = re.findall(STR + rb'|<[0-9A-Fa-f]*>|-?[\d.]+', m.group(1))
            for p in parts:
                if p.startswith(b'('): cur += unesc(p)
                elif p.startswith(b'<'): cur += HEX.get(p[1:-1], '?')
                else:
                    if float(p) < -250: cur += ' '
        elif m.group(2):
            cur += unesc(m.group(2))
        elif m.group(3):
            cur += HEX.get(m.group(3)[1:-1], '?')
        elif m.group(4) is not None:
            if abs(float(m.group(5))) > 0.01:
                lines.append(cur); cur = ''
            else:
                cur += ' '
        elif m.group(6) is not None:
            lines.append(cur); cur = ''
        else:
            lines.append(cur); cur = ''
    lines.append(cur)
    pages.append('\n'.join(l for l in lines if l.strip()))
print('\n=====PAGE=====\n'.join(pages))
