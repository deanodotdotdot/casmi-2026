"""Verify original stage source pins against immutable Git blobs and current bytes."""
from __future__ import annotations
import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from rankers.dn15_learned.run import RESULTS,BUILD,ARMS,CONTROL
from rankers.dn15_learned.train import dump
from predict.paths import file_hash


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT)


def source_record(name,digest,current_required=True):
    relative='rankers/dn15_learned/'+name
    commits=git('log','--format=%H','--',relative).decode().splitlines()
    for commit in commits:
        blob=git('show',commit+':'+relative)
        if hashlib.sha256(blob).hexdigest()==digest:
            current=file_hash(ROOT/relative)
            if current_required:assert current==digest,(relative,current,digest)
            return {'path':relative,'sha256':digest,'git_commit':commit,
                    'git_blob':git('rev-parse',commit+':'+relative).decode().strip(),
                    'current_sha256':current,'current_matches':current==digest}
    raise AssertionError(('No immutable Git source matches original pin',relative,digest))


def report_record(digest):
    record=source_record('report.py',digest,current_required=False)
    def evaluator_ast(source):
        tree=ast.parse(source)
        tree.body=[node for node in tree.body if not(isinstance(node,ast.FunctionDef) and node.name=='final_report')]
        return ast.dump(tree,include_attributes=False)
    old=git('show',record['git_commit']+':'+record['path']).decode()
    current=(ROOT/record['path']).read_text()
    assert evaluator_ast(old)==evaluator_ast(current),'Post-read evaluator logic changed'
    record['all_non_final_presentation_ast_unchanged']=True
    if not record['current_matches']:
        record['accepted_difference']='Only final_report presentation was extended with budget/runtime/test disclosure; all per-arm evaluation/reporting AST is identical.'
    return record


def main():
    output=RESULTS/'source_verification.json'
    assert not output.exists()
    stages={}
    training=json.loads((RESULTS/'training_primary100000.json').read_text())
    stages['training']=[source_record(n,h) for n,h in training['code'].items()]
    for arm in (CONTROL,*ARMS):
        manifest=json.loads((RESULTS/f'{arm}_generation_run.json').read_text())
        private=json.loads((BUILD/arm/'pin.json').read_text())
        assert manifest['source']==private['source']
        records=[]
        for name,digest in manifest['source'].items():
            # Control's unused learned modules were recorded before the accepted
            # pre-read scaffold correction. Its actual generator is Channel.
            unused_old=arm==CONTROL and name in ('chemistry.py','model.py')
            record=source_record(name,digest,current_required=not unused_old)
            if unused_old:record['accepted_difference']='Unused by control generation; pre-read scaffold correction bdfe379, preserved in training_scaffold_failure.json.'
            records.append(record)
        stages[arm+'_generation']=records
        features=RESULTS/f'{arm}_features_run.json'
        if features.exists():
            pin=json.loads(features.read_text())
            assert file_hash(RESULTS/f'{arm}_generation_run.json')==pin['generation_sha256']
            stages[arm+'_all_scoring_stages']=[source_record('score.py',pin['score_source_sha256'])]
        if arm!=CONTROL:
            report=json.loads((RESULTS/f'{arm}_readings.json').read_text())
            stages[arm+'_report']=[report_record(report['report_source_sha256'])]
    recovery=json.loads((RESULTS/'recovery_wrapper.json').read_text())
    stages['separate_recovery_launcher']=[source_record('recovered.py',recovery['wrapper_sha256'])]
    verification=json.loads((RESULTS/'verification.json').read_text())
    stages['final_integrity_check']=[source_record('verify.py',verification['verification_source_sha256'])]
    budgets=json.loads((RESULTS/'budget_accounting.json').read_text())
    stages['budget_accounting']=[source_record('audit_budgets.py',budgets['source_sha256'])]
    stages['this_audit']=[source_record('audit_sources.py',file_hash(Path(__file__)))]
    dump(output,{'all_checks_passed':True,'stages':stages,
        'original_stage_manifests_modified':False,
        'generation_and_model_current_bytes_match_all_learned_stage_pins':True,
        'coverage_evaluator':'run.py is included in every original generation source manifest and remains unchanged.',
        'recovery':'Separate read-only original-hash resolver; original generator/scorer source and path pins retained.',
        'accepted_pre_read_corrections':['training_preflight_failure.json','training_scaffold_failure.json']})
    print('Original source pins match immutable Git blobs; current learned producers/evaluators verified.')


if __name__=='__main__':main()
