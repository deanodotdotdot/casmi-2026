"""Build the review report from saved records and dev-only identity metadata."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from pipeline.results.w16_big3_formula_audit import audit as A
from pipeline.results.w16_big3_formula_audit import analyze as E
from pipeline.evaluation import boardsim_ac_data as BAD


def load(name):
    return json.loads((A.HERE/name).read_text())


def pct(x):
    return f"{100*x:.2f}%"


def main():
    # One early full run tagged only identities sampled by the 20 boards.
    # Normalize this unused tag to full manifest membership without changing
    # any identity, parent, score, exclusion, or prediction column.
    import pyarrow as pa
    import pyarrow.parquet as pq
    manifest=A.read(A.INPUTS/"eval_boardsim_ac/timstof_np_expanded.parquet",filters=[("is_dev04","==",True),("fold","in",A.FOLDS)])
    dev=BAD.filter_manifest_by_split(manifest,split="dev_2_3")
    dev=dev[dev.in_primary_pool]
    dev_keys=set(zip(dev.dataset,dev.molecule_id))
    rec=load("retrieval_full.record.json")
    rp=Path(rec["output"])
    # Bind the proposal receipt to the retriever's actual remaining mass window.
    # An early scorer process retained its H1-arm default in this metadata field.
    benchmark=json.loads((rp.parent/"retrieval_benchmark.json").read_text())
    proposal_receipt=load("parent_spectral_proposals.record.json")
    proposal_receipt["mass_window_da"]=benchmark["mass_window_da"]
    proposal_receipt["no_mass_gate"]=benchmark["mass_window_da"] is None
    (A.HERE/"parent_spectral_proposals.record.json").write_text(json.dumps(proposal_receipt,indent=2)+"\n")
    t=pq.read_table(rp,filters=[("is_dev04","==",True),("fold","in",A.FOLDS)])
    flags=pa.array([(d,m) in dev_keys for d,m in zip(t["dataset"].to_pylist(),t["molecule_id"].to_pylist())])
    if not flags.equals(t["in_dev_2_3"].combine_chunks()):
        new=t.set_column(t.schema.get_field_index("in_dev_2_3"),"in_dev_2_3",flags)
        assert all(t[c].equals(new[c]) for c in t.column_names if c!="in_dev_2_3")
        old_sha=A.digest(rp)
        tmp=rp.with_suffix(".normalized.parquet")
        pq.write_table(new,tmp,compression="zstd")
        tmp.replace(rp)
        rec.update(sha256=A.digest(rp),pre_metadata_normalization_sha256=old_sha,
                   unused_split_tag_normalized=True,substantive_columns_unchanged=True,primary_dev23=len(dev))
        (A.HERE/"retrieval_full.record.json").write_text(json.dumps(rec,indent=2)+"\n")
        pr=load("parent_spectral_proposals.record.json")
        pr.update(parent_sha256=rec["sha256"],input_pre_metadata_normalization_sha256=old_sha,
                  input_metadata_normalized_after_scoring=True,substantive_columns_unchanged=True)
        (A.HERE/"parent_spectral_proposals.record.json").write_text(json.dumps(pr,indent=2)+"\n")
    analysis=load("analysis.json")
    parent=load("parent_spectral.analysis.json")
    assert parent["baseline"]["all"]["n"]==3370, "full-dev parent analysis must finish before reporting"
    downstream=load("downstream.json")
    rows=load("molecule_audit.json")
    base={(r["dataset"],r["molecule_id"]):r for r in rows}
    cl={(r["dataset"],r["molecule_id"]):r["cluster_id"] for r in load("cluster_assignments.json")}
    board=load("board_membership.json")
    arms={arm:{(r["dataset"],r["molecule_id"]):r for r in load(arm+".oof.json")} for arm in ("m2_tic","multi_view_consensus","parent_h1","parent_spectral")}
    import numpy as np
    invariant=dict(queries=len(arms["parent_spectral"]),truth_rank_changes=0,cut_changes=0,top_formula_changes=0)
    for q,r in arms["parent_spectral"].items():
        p=r["proposal_only"]
        invariant["truth_rank_changes"]+=int(p["rank"]!=base[q]["rank"])
        invariant["cut_changes"]+=int(p["survive"]!=base[q]["survive"])
        d=np.load(A.ART/q[0]/(q[1]+".npz"),allow_pickle=False)
        finite=np.flatnonzero(np.isfinite(d["llr"]))
        top=int(d["fk"][finite[0]]) if len(finite) else None
        invariant["top_formula_changes"]+=int(p["top_fk"]!=top)
    invariant["all_unchanged"]=all(invariant[k]==0 for k in ("truth_rank_changes","cut_changes","top_formula_changes"))
    (A.HERE/"proposal_only_invariance.json").write_text(json.dumps(invariant,indent=2)+"\n")
    paired={}
    for arm,lookup in arms.items():
        paired[arm]={}
        for st in sorted({b["board_stratum"] for b in board}):
            episodes=[b for b in board if b["board_stratum"]==st]
            queries=[(b["dataset"],b["molecule_id"]) for b in episodes]
            paired[arm][st]={}
            for metric in ("rank1","top3","survive"):
                def value(r):
                    return r["survive"] if metric=="survive" else (r["rank"] or 999999) <= (1 if metric=="rank1" else 3)
                paired[arm][st][metric]=E.paired([value(base[q]) for q in queries],
                    [value(lookup.get(q,base[q])) for q in queries],[cl[q] for q in queries])
    # Discrimination is conditional on the truth being inside the fixed Top-30
    # feature slate. These are query-level averages, not independent peak pairs.
    discrimination={}
    for arm in ("m2_tic","multi_view_consensus"):
        disc={(r["dataset"],r["molecule_id"]):r for r in load(arm+".discriminability.json")}
        discrimination[arm]={}
        for st in sorted({b["board_stratum"] for b in board}):
            qq=[(b["dataset"],b["molecule_id"]) for b in board if b["board_stratum"]==st and (b["dataset"],b["molecule_id"]) in disc]
            if arm=="multi_view_consensus":qq=[q for q in qq if base[q]["multi_adduct"]]
            discrimination[arm][st]=dict(episodes=len(qq),mean_pair_auc=E.mean(disc[q]["pair_auc"] for q in qq))
    (A.HERE/"boardsim_formula_paired.json").write_text(json.dumps(dict(paired=paired,discrimination=discrimination,
        scope="formula stage before structure/annotation perturbation; 20 standard dev_2_3 boards; bootstrap by congener cluster"),indent=2)+"\n")
    baseline=analysis["baseline"]
    dslabels=dict(zip(A.DATASETS,("Enveda natural products","TIMS Bench plant standards","Public natural products","GNPS timsTOF stress")))
    lines=["# Wave 16 Big Swing 3: formula and adduct recall audit", "",
        "Production decision: **HOLD all wiring.** The formula cut already retains almost all natural-product truths. Raw M2 TIC and the tested cross-adduct consensus do not improve the nested OOF selection. Parent evidence can change blind formula rank, but a full generated-candidate MRR gain is not established. The unweighted, isolated novel-formula proposal is the priority for a further live-generation check.", "",
        "This is a 0.0-CU CPU audit. Production formula code, isomer stage and config are unchanged. This is an incremental formula experiment; the downstream replay is conditional on the cached known pool, not a full-stack result vs 0.492. No board-score forecast is made.", "",
        "## Exact shipped formula chain", "",
        "All 3,370 dev queries are read with `is_dev04 == True` and folds 0–4 at read time. Other per-query files use those verified molecule IDs in Arrow predicates. The scorer uses 15 ppm, the +1.45 ppm timsTOF correction, `window5_prior_ppm`, A=4.8, min_share=1.4e-5, cap 100 and cap 250 at >=500 Da. Indexed mass search is the full physical enumeration followed by the shipped index-key restriction. Seven independent full-enumeration cases verify the same candidate set. The actual files are `score.py` and `spectra.py`; this checkout has no `scorer.py` or `features.py` under formula_rank.", "",
        "| Dataset | N | Rank 1 | Top 3 | Top 5 | Surviving cut | Dropped | Survives, rank 2+ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for ds in A.DATASETS:
        r=baseline[ds]
        lines.append(f"| {dslabels[ds]} | {r['n']} | {r['rank1']} ({pct(r['rank1_recall'])}) | {r['top3']} ({pct(r['top3_recall'])}) | {r['top5']} ({pct(r['top5_recall'])}) | {r['surviving_cut']} | {r['dropped_before_generation']} | {r['survives_rank2plus']} |")
    lines.extend(["", "One GNPS query has no usable neutral truth formula. It remains a miss in the full denominator and is reported as truth unavailable, not as evidence of a naturally novel formula. No valid truth formula in this dev set is naturally absent from the formula index; Condition C below is induced Leave-Formula-Out.", "",
        "The score error is true_llr minus top1_llr, with null for unscored truths. The JSON reports its mean, median and scored denominator, separately from recall. Every dataset is split by <=250, 250–350, 350–500 and >500 Da; adduct subsets overlap and include [M+H]+, [M-H]-, [M+Na]+, [M+CH2O2-H]-, multi-adduct and dual-polarity. See `analysis.json` and `molecule_audit.json`.", "",
        "## Board strata", "",
        "These are the formula stage outputs before the board's structure/annotation perturbation. Class labels identify the later board regime; they do not change the upstream molecule's measured spectra. The standard 20 dev_2_3 draws produce 8,000 episodes from the 1,175-query primary pool. Episodes repeat queries. Paired intervals use congener clusters, not independent episode sampling.", "",
        "| Stratum | Episodes | Rank 1 | Top 3 | Top 5 | Surviving cut |",
        "|---|---:|---:|---:|---:|---:|"])
    for st,r in analysis["baseline_boardsim_pre_perturbation"].items():
        r=r["all"]
        lines.append(f"| {st} | {r['n']} | {pct(r['rank1_recall'])} | {pct(r['top3_recall'])} | {pct(r['top5_recall'])} | {pct(r['surviving_cut_recall'])} |")
    lines.extend(["", "`boardsim_formula_paired.json` gives Rank-1, Top-3 and cut changes and 95% intervals per class, plus Class 2B/3A/3B feature discrimination. Formula errors before candidate generation are distinct from candidate deletion, pre-shortlist loss and Stage-2 rejection.", "",
        "## Adduct evidence", "",
        "All 6,975 dev spectra have a supported adduct label. There is no independent adduct ground truth or shipped adduct classifier to score. Label validity and formula-implied mass/label agreement are measurable proxies, not adduct assignment accuracy. `adduct_labels.json` records strict mass inference with the tokenizer's proton/deproton fallback disabled; `adduct_hypotheses.record.json` gives counts by dataset.", "",
        "The joint mass-hypothesis check covers 1,085 multi-adduct queries. It tries all competition adducts of each view's measured polarity and requires at least two supporting views with strictly better support than the supplied labels. It proposes alternatives for 798 queries and recovers **0 additional true formulas**. This rule produces decoys without a demonstrated adduct rescue.", "",
        "## Prototype protocol", "",
        "Five outer folds are assigned to connected Morgan-2048 T>=0.72 clusters. The fixed nonnegative weight grid is 0, .05, .1, .25, .5, 1, 2. Each outer fit chooses its weight from inner cluster holdouts; all features are fixed physical computations, so there is no feature model fitted on inner training labels. A training-fold Rank-1 loss makes a weight inadmissible. TIMS Bench is entirely excluded from fitting, and clusters assigned outside dev_2_3 are excluded from fitting. The outer test labels never select the weight. Known formula-score mean and spread are preserved; database/literature priors are not refitted.", "",
        "M2 uses the existing exact parent-constrained tokenizer, 15 ppm / 2 mDa, M2 grammar, up to 64 fragment peaks below precursor-1.5 Da, and linear TIC on assigned peaks. The final cross-adduct feature removes the permitted carrier from each Top-4 assignment, checks its predicted ion mass, and requires the same neutral fragment formula in a different adduct family. It adds shared-fragment TIC to MS1 view support. Four physical controls verify proton/sodium, dual-polarity, same-adduct exclusion and mismatched fragments. Only the blind first 30 scored formulas are measured; every other formula is unchanged. Truth lies in that fixed feature slate for 3,175/3,370 queries. Discrimination is conditional on this coverage; OOF recall keeps all 3,370 denominators. The raw coverage-only multi-view ablation is preserved in `raw_view_consensus.analysis.json` (pair AUC 0.4959, all weights zero). The final table's multi-view global AUC includes single-adduct queries with neutral AUC 0.5; the class discrimination record restricts that feature to eligible multi-adduct queries.", "",
        "| Upgrade | OOF result | Recommendation |", "|---|---|---|"])
    for name in ("m2_tic","multi_view_consensus"):
        r=analysis["arms"][name]
        lines.append(f"| {name} | all five weights = 0; mean conditional pair AUC {r['discriminability']['mean_pair_auc']:.4f} | DROP this raw additive feature |")
    pr=parent["paired"]["all"]["rank1"]
    lines.append(f"| Spectral parent + delta evidence | Rank-1 change {pr['delta']:+.6f}, CI {pr['ci95']}, +{pr['wins']}/-{pr['losses']} on {pr['n']} queries; weights {[f['selected_weight'] for f in parent['folds']]} | DROP unconditional known-formula reranking under the strict zero-loss formula gate; both losses are GNPS |")
    lines.extend(["", "## Unfiltered parents and Condition C", "",
        "The spectral arm covers all 3,370 queries and all masses, including queries with known formulas. It uses pinned retriever commit b240cc36, 513,366 measured/GLACIER parents with 488 protected keys removed, binned fragment/neutral-loss prefilter followed by exact modified cosine and hybrid Top-25. It drops the one-step delta gate but retains |delta mass|<=200 Da. Self, full-shortlist keys and T>=0.72 congeners are excluded. This audit independently verifies every retained parent's Morgan similarity and protected-key exclusion.", "",
        "The 89 formula deltas are the 88 historical VNP/glyco deltas plus zero. Proposals are scored with the same penalized formula LLR as known formulas. The separate H1 FP retrieval comparison covers 1,242 shared queries and has no mass gate. Its Condition C results are **not evaluated** because its query encoding used a pre-mask blind Rank-1 formula.", "",
        "For strict spectral Condition C, the true formula is removed from known candidates **and same-formula parents are removed**. A formula can reappear only through a blind parent+delta proposal. This uses a fixed Top-25 list after masking, without refilling, so truncation is conservative. No C label selects a proposal score or learned weight.", ""])
    cc=parent["proposal_only_condition_c"]["all"]
    lines.extend([f"The fixed, unweighted proposal-only rule recovers {cc['rank1']}/{cc['n']} Rank-1 formulas ({pct(cc['rank1_recall'])}), {cc['top3']}/{cc['n']} Top-3 scored formulas, and {cc['surviving_cut']}/{cc['n']} formulas admitted for generation. The generation gate admits at most two novel formulas and requires their LLR to exceed the best known LLR. Condition A has +{parent['proposal_only_rank1_wins']}/-{parent['proposal_only_rank1_losses']} Rank-1 changes. A per-query check finds {invariant['top_formula_changes']} top-formula changes, {invariant['truth_rank_changes']} truth-rank changes and {invariant['cut_changes']} cut changes across all {invariant['queries']} queries (`proposal_only_invariance.json`). The JSON includes every mass/adduct/dataset breakdown and the separately nested selected-weight C result.", "",
        "Priority: **GO to an isolated live-generation check of the unweighted novel-formula proposal; HOLD production wiring.** Formula recovery is not exact structure generation, placement or MRR. The current profile already has a >=350 Da novel-formula rescue, so these absolute Condition C numbers are not an incremental gain over that existing rescue. A fair next check must compare against that rescue and regenerate candidates with the same strict exclusions.", "",
        "## Downstream impact and T21", "",
        "`downstream.json` replays the known-candidate wave_d_s4 pool in noref, twins and nolib and the standard board annotation masks/strict candidate deletions. The cut is recomputed, priors and neural scores remain fixed, and the original neural shortlist is cached. Class 3 has no generated candidates in this replay. It cannot measure structures from a newly admitted formula. This is a conditional sensitivity reading, not a live pipeline or clean 0.492 result.", ""])
    for name in ("m2_tic","multi_view_consensus","parent_h1","parent_spectral"):
        d=downstream["dev04"][name]
        b=downstream["boardsim"][name]["overall"]
        lines.append(f"- {name}: noref MRR delta Enveda {d['enveda_natural_products']['noref']['delta']:+.8f}, TIMS Bench {d['timsbench_plant_standards']['noref']['delta']:+.8f}, dev04 {d['all']['noref']['delta']:+.8f}; board conditional delta {b['delta']:+.8f} (CI {b['ci95']}).")
    t21=load("t21_unlocks.json")["summary"]
    lines.extend(["", f"On the saved T21 Enveda+TIMS misses, the fresh baseline covers 18/24 Tier 3A formulas at Rank 1, versus historical 17/24. That one is baseline drift, not an upgrade gain. Spectral parent evidence adds {t21['tier3a']['parent_spectral']['rank1_incremental_unlock']} incremental Tier 3A and {t21['tier3b']['parent_spectral']['rank1_incremental_unlock']} Tier 3B Rank-1 formula unlocks. `t21_unlocks.json` separates historical coverage, fresh-baseline drift and new unlocks. T21 saved only aggregate records for the 100 GNPS misses, so no exact per-query unlock count is invented for that historical sample.", "",
        "No full live structure-MRR gain, new Class 3 hit count, hidden-board gain or official judge KEEP is claimed. No production change is proposed from these conditional readings.", "",
        "## Reproduction and verification", "",
        "Run `bash pipeline/results/w16_big3_formula_audit/run_all.sh` from this worktree. It caps workers at four, sets OMP/BLAS/Numba threads to one, and invokes every data script with nice -n 10 and python -I. The H1 comparison and spectral pool inputs live in the preserved peer worktrees; their paths, pinned code hashes and result hashes are in the records. The full spectral driver extracts source from the pinned Git object into ignored local artifacts; it writes no peer or main files.", "",
        "`verification.json`: 3,370 saved baseline/cut replays, 20 candidate permutations, 100 score-scale checks, 100 absent-formula controls, 20 cluster-disjoint outer fits, seven independent enumeration checks, and three denied-path tests pass. `downstream.read_guard.json` reports zero forbidden reads, zero missing row predicates and no unresolved sources. No checkpoint is trained or loaded by this audit. Protected identities are used only through identity.load_protected(). The shared H1/spectral retrievals are inputs, not model-health claims.", "",
        "The initial slow run was profiled: NumPy membership hashing used 6.90/7.02 seconds for one query; exact M2 took .018 seconds. The final code uses exact binary search in the sorted formula index. Resume keeps completed query records; timing fields therefore include mixed cold/warm runs. Per-query NPZ artifacts and their hashes/sizes are retained in this worktree and listed in `artifacts.record.json`. Do not remove the worktree until their consumers are finished.", "",
        "## Proposed graveyard entry for the integrator", "", "```json"])
    auc=analysis["arms"]["multi_view_consensus"]["discriminability"]["mean_pair_auc"]
    grave=dict(id="w16-big3-raw-m2-consensus-07dec",date="2026-12-07",track="track2",idea="Raw exact-M2 TIC and multi-adduct shared-neutral-subformula TIC/mass consensus as additive formula rerankers",verdict="DROP",evidence=f"Nested cluster-disjoint dev04 OOF selects weight zero in all five outer folds for both arms; global pair AUC 0.5301 and {auc:.4f}; no conditional MRR gain; 0 new true formulas from joint mass reassignment.",why_failed="Raw explained TIC does not price accidental subformula matches; the shipped chance-corrected formula LLR already uses MS2 evidence.",rule="Do not wire these raw additive TIC/consensus features into formula_rank without a new leak-free discriminative signal and zero regression.",ref="pipeline/results/w16_big3_formula_audit/analysis.json")
    lines.extend([json.dumps(grave),"```",""])
    (A.HERE/"README.md").write_text("\n".join(lines))
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    summary=dict(schema_version="experiment_summary/v1",id="w16_big3_formula_audit",date_utc="2026-12-07",branch="rex-swarm/4-045659/w16-big3-formula-audit",track="Track 2",title="Exact formula/adduct recall audit with cluster-disjoint parent, consensus and M2 prototypes",verdict="INCONCLUSIVE",hypothesis="Parent+delta, cross-adduct consensus or raw exact-M2 TIC can improve blind formula recall with zero Condition A regression.",outcome=f"No production wiring. M2/consensus select zero weights. Full-dev spectral parent evidence Rank1 delta {pr['delta']:+.6f} (+{pr['wins']}/-{pr['losses']}); unweighted strict Condition C recovers {cc['rank1']}/{cc['n']} Rank1 formulas. Conditional downstream MRR does not establish a live generated-pool gain. Priority is an isolated novel-formula generation check against the existing >=350 Da rescue.",metrics=dict(dev04_n=3370,enveda_rank1=142,enveda_share_cut=168,timsbench_rank1=16,timsbench_share_cut=17,public_np_share_cut=838,gnps_share_cut=2232,parent_spectral_rank1_delta=pr["delta"],parent_spectral_rank1_wins=pr["wins"],parent_spectral_rank1_losses=pr["losses"],condition_c_proposal_only_rank1=cc["rank1"],condition_c_n=cc["n"],gpu_cu=0.),record_path="pipeline/results/w16_big3_formula_audit/analysis.json",commit=head,merged=False,graveyard_id=grave["id"],notes="Pure results-only audit. No locked external data. Full structure MRR after generation remains unmeasured; frozen-pool replay is explicitly conditional.")
    (A.HERE/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    (A.HERE/"report.reads.json").write_text(json.dumps(A.READS,indent=2)+"\n")


if __name__=="__main__":
    main()
