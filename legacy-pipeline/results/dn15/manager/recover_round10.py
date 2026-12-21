"""Recover lost round10 inputs privately; only an ORIGINAL hash match clears a file."""
import gzip,hashlib,json,shutil,subprocess
from pathlib import Path
from datetime import datetime,timezone
import pandas as pd
ROOT=Path(__file__).resolve().parents[3]
DEST=ROOT/'build/dn15_recovery/round10'

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    pin=json.loads(Path('/home/dean/mass-spec-dn15-search/results/dn15/search/panel.json').read_text())
    inputs={**pin['inputs'],**pin['baseline_files']}
    record={'utc':datetime.now(timezone.utc).isoformat(),'missing_root':'/home/dean/mass-spec-c3-round10','recovered':{},'attempts':{}}
    for original,h in inputs.items():
        if '/mass-spec-c3-round10/' not in original:continue
        relative=original.split('/mass-spec-c3-round10/')[1]
        local=ROOT/relative
        if local.is_file() and digest(local)==h:
            target=DEST/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(local,target)
            record['recovered'][relative]={'sha256':h,'method':'existing tracked exact copy'}
    for relative,expected in [('predict/merge_params.json','5a1e7fdebacb6def8cac2d304e51a08ac0523834c5c8edac69c766f3351e9731'),('predict/class3/channel_c3.json',json.loads((ROOT/'results/c3_followups/ranking_run.json').read_text())['model_sha256'])]:
        commits=subprocess.check_output(['git','log','--all','--format=%H','--',relative],cwd=ROOT,text=True).splitlines()
        for commit in commits:
            value=subprocess.check_output(['git','show',commit+':'+relative],cwd=ROOT)
            if hashlib.sha256(value).hexdigest()==expected:
                target=DEST/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(value)
                record['recovered'][relative]={'sha256':expected,'method':'git blob','commit':commit};break
        assert relative in record['recovered'],relative
    evals=pd.read_parquet('/home/dean/mass-spec-dn15-spectra/build/dn15_spectra/evaluation.parquet')
    safe=pd.read_parquet('/home/dean/mass-spec-dn15-learned/build/dn15_learned/query_inputs.parquet')
    assert list(zip(evals.molecule_id,evals.condition))==list(zip(safe.molecule_id,safe.condition))
    evals['keys']=safe['keys']
    columns=['molecule_id','group','mass','n_spectra','answer','original_panel','cost_id','condition','keys']
    jobpath=DEST/'build/c3_followups/jobs.parquet'
    evals[columns].to_parquet(jobpath,index=False)
    rel='build/c3_followups/jobs.parquet';expected=pin['jobs_sha256'];actual=digest(jobpath)
    record['attempts'][rel]={'actual':actual,'expected':expected,'match':actual==expected}
    if actual==expected:record['recovered'][rel]={'sha256':actual,'method':'byte-exact reserialization from separately pinned worker tables'}
    with gzip.open('/home/dean/mass-spec-dn15-formula/build/dn15_formula/generation_inputs.json.gz','rt') as f:payload=json.load(f)
    for condition,rel,expected in [('class1','build/c3_followups/analogues_class1.parquet',pin['class1_deep_sha256']),('exact','build/radius/analogues_deep.parquet',pin['class3_deep_sha256'])]:
        records=[]
        for j in payload:
            if j['condition']!=condition:continue
            for key,smiles,rank,sim,cos,ent,dm in j['references']:
                records.append((j['molecule_id'],rank,key,sim,cos,ent,dm))
        pd.DataFrame(records,columns=['molecule_id','rank','key','sim','cos','ent','dm']).to_parquet(DEST/rel,index=False)
        actual=digest(DEST/rel)
        record['attempts'][rel]={'actual':actual,'expected':expected,'match':actual==expected,'rows':len(records)}
        if actual==expected:record['recovered'][rel]={'sha256':actual,'method':'byte-exact reserialization of complete pinned worker reference payloads'}
    out=ROOT/'results/dn15/manager/recovery_attempt_1.json'
    with out.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
    print(json.dumps(record,indent=2))
if __name__=='__main__':main()
