"""Print tables and rule text from the PMC JATS XML of Kind & Fiehn 2007 (data only; no execution)."""
import re, sys
import xml.etree.ElementTree as ET
path = sys.argv[1]
root = ET.parse(path).getroot()
def text(el):
    return ' '.join(' '.join(el.itertext()).split())
for tw in root.iter('table-wrap'):
    label = tw.findtext('label') or ''
    cap = tw.find('caption')
    print('==', label, '|', text(cap) if cap is not None else '')
    tbl = tw.find('table')
    if tbl is None:
        continue
    for tr in tbl.iter('tr'):
        print('   ', ' | '.join(text(c) for c in tr))
body = root.find('.//body')
for sec in body.iter('sec'):
    t = sec.findtext('title') or ''
    if re.search(r'[Rr]ule', t):
        print('\n#### SECTION:', t)
        for p in sec.findall('p'):
            print('  P:', text(p)[:1800])
