"""Render the experiment summary and README results from saved JSON records."""
from pathlib import Path
import json
import subprocess
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def load(name):return json.loads((HERE/name).read_text())
def pct(v):return f'{100*v:.2f}%'
def ci(v):return f'[{100*v[0]:.2f}, {100*v[1]:.2f}]'

def run():
    reports={a:load(f'generation_{a}_report.json') for a in ('h1','spectral')}
    board=reports['spectral']['slices']['boardsim_ac dev_2_3']['arms']['blind_top3_hit100']['3b']
    parity=load('context_query_only_parity.json')
    assert parity['passed']
    out=['<!-- BEGIN RESULTS -->',
        '**Verdict: INCONCLUSIVE.** The spectral-parent beam has useful generation headroom, especially on the anchors. No scored admission path or end-to-end gain is established. The initial shared context read extra dev04 cube rows, including board-sealed clusters, before query selection. The final query-only replay reproduces every baseline/routing field exactly. This is a disclosed protocol exception; this archive does **not** claim zero sealed-cluster row reads.',
        '',
        '| Parent arm | Dataset | N | Blind Rank-1 Hit25 / 50 / 100 | Blind Top-3 Hit25 / 50 / 100 | One-hop → union Hit100 | Net-new pp [95% cluster CI] | Eligible new hits |',
        '|---|---|---:|---|---|---|---|---|']
    short={'boardsim_ac dev_2_3':'boardsim dev_2_3',
        'Enveda natural products (enveda_0_4)':'Enveda natural products',
        'TIMS Bench plant standards (timsbench)':'TIMS Bench plant standards'}
    for arm in ('h1','spectral'):
        for ds,r in reports[arm]['slices'].items():
            ns=[]
            for nf in (1,3):
                ns.append(' / '.join(str(r['arms'][f'blind_top{nf}_hit{k}']['standalone_hits']) for k in (25,50,100)))
            b=r['arms']['blind_top3_hit100']['3b']
            out.append(f"| {arm} | {short[ds]} | {r['n']} | {ns[0]} | {ns[1]} | {b['baseline_hits']} → {b['combined_hits']} | {100*b['delta']:.2f} {ci(b['cluster_ci95'])} | {b['eligible_net_new_hits']}/{b['net_new_hits']} |")
    out.extend(['',f"On boardsim, the spectral arm alone has 187/1,175 Hit100 answers (15.91%). The union with one-hop Reach is 348/1,175 (29.62%). It clears the **25% total-generation floor**, falls short of **30% total generation**, and adds **6.47 pp**, below the **10 pp net-new** target. The weak-margin trigger covers **34/76 (44.74%)** net-new hits. The union's zero losses are mechanical because existing candidates are retained; they are not evidence of harmless ranked placement.",
        '',
        'The one-hop answer-out (Class 3A) and strict cluster-out (Class 3B) controls, all Hit25/50/100 values, H1-only pruning diagnostics, parent-rank retention, per-query candidates, and paired cluster intervals are in the full JSON/JSONL records. The same strongly cluster-out-filtered search is used for the Class 3A diagnostic; no looser-parent Class 3A search was run.',
        '',
        'The spectral parent arm reaches T≥0.60 parents at Top25 for 40.51% of boardsim queries, 69.05% of Enveda and 52.94% of TIMS Bench. The H1 Morgan-4096 arm reaches 8.00%, 26.19% and 5.88%. Full P=5/10/20/25 tables at T≥0.50 and T≥0.60 are in `parent_recall.json` and `spectral_parent_recall.json`. These are actual ranked retrievals. M1’s earlier virtual ranks used a structurally selected closest parent on a restricted miss cohort and are not a like-for-like baseline.',
        '',
        'The final placement diagnostic freshly scores the surviving known Top-1 after Tier 3B deletion and compares it with the new slate using the same installed MA-1A checkpoint and the same formula-LLR term. The old known-score cache failed CPU parity and is not used. `placement_design_full.json` forces the isolated insertion on the actual full in-database base orders: all 1,242 retain their original first row. This establishes the structural Rank-1 guard, not a scored admission policy. No new candidate is sent through the active one-hop specialist.',
        '',
        'Runtime is a planning projection, not a measured Kaggle result. The spectral beam averages 1.28 worker seconds/query; H2/pruning averages 0.68 CPU seconds/query. With three CPU generation workers, one second/query reserved for blind-formula H1 encodings, the actual retained Top25 pair counts, and the historical T20 0.045-second Stage-2 pair estimate, the 2×T4 planning range is **15–29 minutes for 400 molecules** and **46–87 minutes for 1,200**. The slow bound allows 2× slower CPU work and no H2 GPU speedup. Cold startup and the existing baseline are extra. The measured generation/retrieval/H2 components alone project to about 4–5 and 13–15 minutes. See `generation_spectral_report.json` for each assumption.',
        '',
        'The two source records describe a fixed generic two-cut bridge catalog plus COCONUT one-cut MMP edit pairs. This run does not establish a newly mined two-cut COCONUT library or training-source congener independence. It should not be used to reject a broader editor or to authorize a production change.',
        '',
        '**Next step:** retain spectral parent retrieval and the strong anchor headroom for the neural-editor workstream. A dedicated novel-versus-in-DB admission head and a clean end-to-end dev-only evaluation are needed before any shipping decision. No board forecast or submission score is assigned.',
        '<!-- END RESULTS -->'])
    p=HERE/'README.md'
    text=p.read_text()
    if '<!-- BEGIN RESULTS -->' in text:
        start=text.index('<!-- BEGIN RESULTS -->');end=text.index('<!-- END RESULTS -->')+len('<!-- END RESULTS -->')
        text=text[:start]+'\n'.join(out)+text[end:]
    else:
        pos=text.index('\n')+1
        text=text[:pos]+'\n'+'\n'.join(out)+'\n'+text[pos:]
    text=text.replace('The full audit is in progress; the completed records below distinguish measured generation from untested admission.',
        'The complete audit records distinguish measured generation from untested admission.')
    p.write_text(text)
    branch=subprocess.check_output(['git','--no-optional-locks','branch','--show-current'],cwd=ROOT,text=True).strip()
    commit=subprocess.check_output(['git','--no-optional-locks','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    summary=dict(schema_version='experiment_summary/v1',id='w16_big1_unfilt_2hop',date_utc='2026-12-07',branch=branch,
        track='track2',title='Unfiltered-parent blind-formula two-hop beam: generation headroom, isolated admission untested',
        verdict='INCONCLUSIVE',hypothesis='Unfiltered spectral parents plus a formula-directed curated/MMP beam can add at least 10 pp exact cluster-out hits, or reach 25–30% total generation recall, without mixing into active one-hop specialist pools.',
        outcome='0 CU generation-only audit. Spectral blind Top3 Hit100 adds 76/1175 exact hits: one-hop 272 -> union348 (29.62%, +6.47 pp [5.03,8.27]); 34/76 new hits pass weak-margin eligibility. Enveda adds27/168 and TIMS adds6/17. The25% union floor passes;30% and10pp do not. No calibrated admission or end-to-end result. Initial shared context materialized extra dev04 rows including board-sealed clusters; query-only baseline/routing replay is exact and the exception is disclosed.',
        metrics=dict(colab_cu_spent=0.,casmi_files_read=0,external_check_rows_read=0,sealed_board_episodes_evaluated=0,
            initial_context_extra_dev04_rows=2128,zero_sealed_cluster_row_read_claim=False,query_only_context_parity=parity['passed'],
            boardsim_n=1175,parent_pool_n=512878,spectral_top25_parent_t60=.4051063829787234,
            h1_top25_parent_t60=.08,spectral_blind_top3_hit100=187,spectral_baseline_hits=272,spectral_union_hits=348,
            spectral_net_new_hits=76,spectral_net_new_pp=6.468085106382978,spectral_delta_ci95=board['cluster_ci95'],
            eligible_net_new_hits=34,eligible_net_new_fraction=34/76,structural_H_top1=0.,
            enveda_net_new_hits=27,timsbench_net_new_hits=6,scored_admission_enabled=False),
        record_path='pipeline/results/w16_big1_unfilt_2hop/README.md',commit=commit,merged=False,
        graveyard_id='w16-big1-unfiltered-twohop-fast-companion-07dec',
        notes='Generation audit only; generic bridge catalog, not new empirical two-cut mining. Protocol exception retained in README and raw read receipts; no unqualified sealed-zero claim. All production files unchanged.')
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':run()
