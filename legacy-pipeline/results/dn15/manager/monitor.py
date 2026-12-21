"""Read-only DN15 liveness/checkpoint snapshot; no candidate metrics are read."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path('/home/dean/mass-spec-dn15-manager')

def main():
    plan = json.loads((ROOT/'results/dn15/manager/experiment_plan.json').read_text())
    rows = []
    pauses = []
    for path in (ROOT/'results/dn15/manager').glob('*_scheduling_pause.json'):
        resume=path.with_name(path.name.replace('_pause.json','_resume.json'))
        if not resume.exists():
            doc=json.loads(path.read_text())
            pauses.append({'family':doc['family'],'arm':doc['arm'],'since':doc['utc'],'receipt':str(path.relative_to(ROOT))})
    for record in plan['records']:
        family = record['family']
        root = ROOT.with_name('mass-spec-dn15-'+family)
        result = root/'results/dn15'/family
        build = root/('build/dn15_'+family)
        decision = root/record['decision_path']
        receipt=root/f'experiments/dn15-{family}.result.json'
        completed=receipt.exists() and json.loads(receipt.read_text()).get('state')=='completed'
        counts = {}
        score_counts = {}
        for arm in record['arms']:
            suffix = {'assembly': 'jobs', 'formula': 'candidates', 'learned': 'jobs', 'spectra': 'candidates', 'search': ''}[family]
            counts[arm] = len(list((build/arm/suffix).glob('*.json.gz')))
            if family == 'search':
                score_counts[arm] = len(list((build/arm/'scores').glob('*.json.gz')))
        logs = sorted(set(build.glob('*.log')) | set(build.glob('logs/*.log')) | set(result.glob('*.log')) | set(result.glob('*/*.log')))
        tails = {}
        for p in logs:
            if not p.is_file(): continue
            with p.open('rb') as f:
                f.seek(max(0,p.stat().st_size-1000))
                lines=f.read().decode(errors='replace').splitlines()
            tails[str(p.relative_to(root))]=lines[-2:]
        rows.append({'family':family,'branch_head':subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
                     'live':subprocess.run(['tmux','has-session','-t','agent-dn15-'+family],capture_output=True).returncode==0,
                     'decision_hash_matches':hashlib.sha256(decision.read_bytes()).hexdigest()==record['decision_sha256_at_review'],
                     'checkpoints':counts,'score_checkpoints':score_counts,'log_tails':tails,'assignment_completed':completed})
    snapshot = {'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'workers':rows,'pending_scheduling_resumes':pauses}
    (ROOT/'results/dn15/manager/current_snapshot.json').write_text(json.dumps(snapshot,indent=2)+'\n')
    if '--brief' in sys.argv:
        print(snapshot['utc'])
        if pauses: print('PRESERVED-STATE PAUSES:', ', '.join(p['family']+'/'+p['arm'] for p in pauses))
        for r in rows:
            print(r['family'], 'completed' if r['assignment_completed'] else ('live' if r['live'] else 'STOPPED'), r['checkpoints'], 'decision_ok='+str(r['decision_hash_matches']))
            if any(r['score_checkpoints'].values()): print('scored jobs:', r['score_checkpoints'])
            if r['family'] == 'learned':
                for k, v in r['log_tails'].items():
                    if k.endswith('training_primary100000_retry2.log') and v: print('training:', v[-1])
    else:
        print(json.dumps(snapshot,indent=2))

if __name__ == '__main__':
    main()
