"""Check a completed worker receipt against immutable Git evidence before merging."""
import hashlib,json,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
BASE='1898952418274ae2645b4098279dc83132a6f771'
def git(root,*args):return subprocess.check_output(['git','-C',str(root),*args])
def sha(data):return hashlib.sha256(data).hexdigest()
def main():
    family=sys.argv[1]
    assert family in ('assembly','formula','learned','spectra','search')
    root=ROOT.with_name('mass-spec-dn15-'+family)
    assert not git(root,'status','--porcelain').strip(),'Wait for a clean finished branch'
    head=git(root,'rev-parse','HEAD').decode().strip()
    assert git(root,'branch','--show-current').decode().strip()=='lab/dn15-'+family
    receipt_path=root/f'experiments/dn15-{family}.result.json'
    receipt=json.loads(receipt_path.read_text())
    assert receipt['state']=='completed'
    result=receipt['result'];commit=result['commit']
    changed=git(root,'diff','--name-only',BASE,head).decode().splitlines()
    owns=receipt['definition']['owns']+[f'experiments/dn15-{family}.result.json']
    assert all(any(p==o or p.startswith(o+'/') for o in owns) for p in changed)
    assert not any(Path(p).suffix in ('.parquet','.npy','.npz','.pt','.pkl','.gz') for p in changed),'Unexpected committed payload'
    checks=[]
    for e in result['evidence']:
        path=Path(e['path']);rel=str(path.relative_to(root))
        historical=sha(git(root,'show',f'{commit}:{rel}'))
        current=sha(path.read_bytes())
        assert historical==current==e['sha256'],(rel,'receipt evidence changed')
        checks.append({'path':rel,'sha256':current})
    source_checks={}
    for p,h in result['source']['files'].items():
        if p.startswith(f'rankers/dn15_{family}/') or p==f'tests/test_dn15_{family}.py':
            assert sha(git(root,'show',f'{commit}:{p}'))==h
            assert sha((root/p).read_bytes())==h
            source_checks[p]=h
    assert source_checks
    after=git(root,'diff','--name-only',commit,head).decode().splitlines()
    assert not any(p.startswith('rankers/') or p.startswith('tests/') for p in after),'Scientific code changed after result receipt'
    learning=json.loads((root/f'experiments/dn15-{family}.learning.json').read_text())
    assert learning['mechanisms'] and learning['populations'] and learning['regimes']
    doc={'utc':datetime.now(timezone.utc).isoformat(),'family':family,'worker_head':head,'result_commit':commit,
         'receipt_sha256':sha(receipt_path.read_bytes()),'receipt_state':receipt['state'],'evidence':checks,
         'owned_source_sha256':source_checks,'changed_paths':changed,'post_result_paths':after,
         'ownership_matches':True,'private_payloads_committed':False,'all_receipt_hashes_match':True,
         'integration':'pending --no-ff merge into lab/dn15-manager; integrated test suite remains required'}
    out=ROOT/f'results/dn15/manager/{family}_integration_review.json'
    with out.open('x') as f:json.dump(doc,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in doc.items() if k not in ('evidence','owned_source_sha256','changed_paths','post_result_paths')}))
if __name__=='__main__':main()
