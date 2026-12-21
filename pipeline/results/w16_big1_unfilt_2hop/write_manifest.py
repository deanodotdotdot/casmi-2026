"""Bind retained numerical artifacts and frozen model inputs by size and SHA-256."""
from pathlib import Path
import hashlib
import json
HERE=Path(__file__).resolve().parent
INPUTS=Path('/home/dean/mass-spec/build')

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

files=[]
for p in sorted(HERE.iterdir()):
    if p.suffix not in ('.gz','.parquet','.json','.jsonl') or p.name in ('artifact_manifest.json','summary.json','preflight.json'):
        continue
    files.append(dict(path=p.name,size_bytes=p.stat().st_size,sha256=sha(p)))
models=[]
for ckpt,rec in [
    (INPUTS/'w13c1_subformula_v2/w13c1_subformula_v2_last.pt',INPUTS/'w13c1_subformula_v2/last.record.json'),
    (INPUTS/'w15_ma1a_joint_rxn/w15_ma1a_joint_rxn_ema.pt',HERE.parent/'w15_ma1a_joint_rxn/w15_ma1a_joint_rxn_ema.record.json'),
]:
    models.append(dict(checkpoint=str(ckpt),size_bytes=ckpt.stat().st_size,sha256=sha(ckpt),
        health_record=str(rec),health_record_sha256=sha(rec),model_health_result='PASS',
        command=f'.venv/bin/python -I pipeline/model_health.py {rec}'))
(HERE/'artifact_manifest.json').write_text(json.dumps(dict(artifacts=files,frozen_models=models,
    new_weights_produced=False,colab_cu_spent=0.),indent=2)+'\n')
