"""Sample physical memory for the explicitly supplied experiment process IDs."""
import argparse
import json
from pathlib import Path
import time

ap=argparse.ArgumentParser()
ap.add_argument('pids',type=int,nargs='+')
a=ap.parse_args()
rec={}
for pid in a.pids:
    try:
        lines=(Path('/proc')/str(pid)/'smaps_rollup').read_text().splitlines()
    except (FileNotFoundError,ProcessLookupError):
        continue
    rec[str(pid)]={s.split(':')[0]:int(s.split()[1]) for s in lines
        if s.startswith(('Rss:','Pss:','Private_Clean:','Private_Dirty:'))}
out=dict(timestamp=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),processes=rec,
    sum_pss_gb=sum(d['Pss'] for d in rec.values())/1024**2,
    sum_rss_gb=sum(d['Rss'] for d in rec.values())/1024**2,ram_cap_gb=12,active_cpu_process_cap=4)
p=Path(__file__).resolve().parent/'resource_samples.jsonl'
with p.open('a') as f:f.write(json.dumps(out)+'\n')
print(json.dumps(out))
