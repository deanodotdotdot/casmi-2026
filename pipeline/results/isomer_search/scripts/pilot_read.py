"""The one reading of the enumerate-and-score pilot (pipeline/docs/enumerate-and-score.md, section 10.2, and the
registration of 16 November 2026): pipeline/evaluation/search_reader.py over the pilot's runs (pilot.py run), per
setting, joined to the answers here and nowhere before.

  /home/dean/mass-spec/.venv/bin/python -I pipeline/results/isomer_search/scripts/pilot.py read --record pipeline/results/isomer_search/pilot.json

Per setting (depth 1, depth 3), on the whole panel and on its molecules unseen by all three models (Step 0's flags):
  checks       before any figure: 256 molecules in every condition; the answer-hidden baseline places no answer; with
               the ordinary database no generated candidate is an answer (no answer retained or admitted: the index
               holds every answer); every search finished
  coverage     searched, supported, the answer's formula among the selected, a seed available, answers that carry a
               formal charge, seeds refused by reason
  mechanism    with the answer hidden: the answer among the scored neighbours (exact, from the ledger's SMILES), the
               retained proposals, the admitted candidates and the first 25, by the depth of its first scoring and the
               rank of its seed; qualified for GLACIER's term
  decision     G, H, p0, pB and the bars of section 10.3 with 95% intervals (5,000 paired resamples, seed 20261114,
               grouped by global identity); the expected change p G - (1 - p) H at the archive's shares of absent
               answers, 0.1 to 0.37, from the same resamples
  ordinary     Hit@1, Hit@10, Hit@25 and MRR@25 of the baseline and the treatment; answers improved, unchanged, worsened
               or pushed out of the first 25; the paired difference (-H)
  curve        G and H with the generated prior shifted by -4 to +8 log units and under r / N_new
  control      the random-seed control (answer-hidden): its G and reach against the treatment's, paired
  plausibility generated rows in the first 25 with a new small ring or a novel atom environment
  cost         the searches' molecules by status, expanded states, distinct neighbours, conversions, seconds
Every figure says the number of molecules it rests on. Nothing is chosen from it.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import step1 as S1  # noqa: E402

SETTINGS = ("d1", "d3")
SHARES = (0.1, 0.2, 0.3, 0.37)  # the archive's range of the share of answers in no database (the lookup design)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _interval(values: np.ndarray, point: float) -> dict:
    with np.errstate(all="ignore"):
        return {"value": float(point), "interval": [float(np.nanpercentile(values, 2.5)), float(np.nanpercentile(values, 97.5))]}


def share_change(hidden: pd.DataFrame, ordinary: pd.DataFrame) -> dict:
    """p G - (1 - p) H at each of SHARES, with intervals from the decision's resamples (same seed, same groups)."""
    from pipeline.evaluation import search_reader as RD
    h, o = hidden.set_index("case_id"), ordinary.set_index("case_id")
    ids = sorted(set(h.index) & set(o.index))
    g = h.loc[ids].rr.to_numpy(float)
    l = o.loc[ids].rr_baseline.to_numpy(float) - o.loc[ids].rr.to_numpy(float)
    groups = h.loc[ids].component_id.to_numpy()
    boot = RD.bootstrap(groups, lambda idx: np.array([g[idx].mean(), l[idx].mean()]) if len(idx) else np.full(2, np.nan))
    out = {}
    for p in SHARES:
        out[str(p)] = _interval(p * boot[:, 0] - (1 - p) * boot[:, 1], p * g.mean() - (1 - p) * l.mean())
    return out


def hits(df: pd.DataFrame, col: str) -> dict:
    p = df[col]
    n = len(df)
    return {"molecules": n, "hit1": int((p == 1).sum()), "hit10": int((p <= 10).sum()), "hit25": int((p <= 25).sum()),
            "mrr25": float(np.mean([0.0 if pd.isna(x) else 1.0 / x for x in p])) if n else None}


def mechanism(h: pd.DataFrame) -> dict:
    """The answer-hidden losses, step by step, and by the depth of the answer's first scoring and its seed's rank."""
    n = len(h)
    out = {"molecules": n, "searched": int(h.formulas_searched.gt(0).sum()), "reach": int(h.reach.sum()), "retained": int(h.retained.sum()),
           "admitted": int(h.admitted.sum()), "qualified": int(h.qualified.sum()), "in_first_25": int((h.admitted & (h.rr > 0)).sum()),
           "first_place": int((h.place == 1).sum())}
    for col, name in (("reach_depth", "reach_by_depth"), ("reach_seed", "reach_by_seed_rank"), ("retained_depth", "retained_by_depth"),
                      ("retained_seed", "retained_by_seed_rank")):
        out[name] = {str(int(k)): int(v) for k, v in h[col].dropna().value_counts().sort_index().items()}
    a = h[h.admitted]
    out["admitted_by_retained_depth"] = {str(int(k)): int(v) for k, v in a.retained_depth.dropna().value_counts().sort_index().items()}
    out["in_first_25_by_retained_depth"] = {str(int(k)): int(v) for k, v in a[a.rr > 0].retained_depth.dropna().value_counts().sort_index().items()}
    return out


def curve_readings(adapter_h: Path, adapter_o: Path, h: pd.DataFrame, o: pd.DataFrame, acc: dict) -> dict:
    from pipeline.evaluation import search_reader as RD
    ch, co = RD.curve(adapter_h), RD.curve(adapter_o)
    out = {}
    for pnt in ch:
        g = [RD.rr(RD.place([k for k, _ in ch[pnt].get(m, [])], [s for _, s in ch[pnt].get(m, [])], acc[m])) for m in h.case_id]
        t = [RD.rr(RD.place([k for k, _ in co[pnt].get(m, [])], [s for _, s in co[pnt].get(m, [])], acc[m])) for m in o.case_id]
        out[str(pnt)] = {"G": float(np.mean(g)), "H": float(o.rr_baseline.mean() - np.mean(t)), "molecules": len(g)}
    return out


def search_costs(sdir: Path) -> dict:
    m = pq.read_table(sdir / "molecules.parquet").to_pandas()
    rec = json.loads((sdir / "record.json").read_text())
    from pipeline.formula_rank.stage import quantiles
    return {"by_status": m.status.value_counts().to_dict(), "expanded_states": int(m.expanded_states.sum()), "distinct_neighbours": int(m.distinct_products.sum()),
            "identity_conversions": int(m.identity_conversions.sum()), "cache_hits": int(m.neighbourhood_cache_hits.sum()),
            "n_scored": quantiles(m.n_scored), "cpu_seconds_per_query": quantiles(m.cpu_seconds_search), "seconds": rec["timing_s"],
            "products": rec["counts"]["products"], "session": rec.get("session")}


def control_vs_treatment(c: pd.DataFrame, t: pd.DataFrame) -> dict:
    from pipeline.evaluation import search_reader as RD
    c, t = c.set_index("case_id"), t.set_index("case_id")
    ids = sorted(set(c.index) & set(t.index))
    gc, gt = c.loc[ids].rr.to_numpy(float), t.loc[ids].rr.to_numpy(float)
    ac, at = c.loc[ids].admitted.to_numpy(float), t.loc[ids].admitted.to_numpy(float)
    rc, rt = c.loc[ids].reach.to_numpy(float), t.loc[ids].reach.to_numpy(float)
    groups = t.loc[ids].component_id.to_numpy()
    boot = RD.bootstrap(groups, lambda idx: np.array([gc[idx].mean() - gt[idx].mean(), ac[idx].mean() - at[idx].mean(), rc[idx].mean() - rt[idx].mean()])
                        if len(idx) else np.full(3, np.nan))
    return {"molecules": len(ids), "G_control": float(gc.mean()), "G_treatment": float(gt.mean()),
            "G_difference": _interval(boot[:, 0], gc.mean() - gt.mean()),
            "admitted_control": int(ac.sum()), "admitted_treatment": int(at.sum()), "admitted_share_difference": _interval(boot[:, 1], ac.mean() - at.mean()),
            "reach_control": int(rc.sum()), "reach_treatment": int(rt.sum()), "reach_share_difference": _interval(boot[:, 2], rc.mean() - rt.mean())}


def read(out: Path, record: Path) -> dict:
    from pipeline.evaluation import catalog
    from pipeline.evaluation import search_reader as RD
    from pipeline.formula import rules as R
    t0 = time.time()
    run = json.loads((out / "run.json").read_text())
    cases = [p["case_id"] for p in run["panel"]]
    comp = {p["case_id"]: p["component_id"] for p in run["panel"]}
    answers = catalog.answers(S1.DATASET, S1.EVALUATION)
    answers = answers[answers.case_id.isin(set(cases))]
    acc = RD.accepted(answers)
    afk: dict = {}
    for c, f in zip(answers.case_id, answers.formula):
        v = R.parse_formula(f) if isinstance(f, str) else None
        if v is not None:
            afk.setdefault(c, set()).add(int(R.pack_keys(v[None, :])[0]))
    expo = pq.read_table(S1.OWN / "exposure" / "exposure.parquet", columns=["case_id", "unseen_all_three", "unseen_mist"]).to_pandas().set_index("case_id")
    unseen = {c for c in cases if c in expo.index and bool(expo.loc[c, "unseen_all_three"])}
    unseen_mist = {c for c in cases if c in expo.index and bool(expo.loc[c, "unseen_mist"])}
    doc = {"rule": " ".join(__doc__.split("\n\n")[1].split()), "panel": {"molecules": len(cases), "unseen_by_all_three": len(unseen),
           "unseen_by_mist": len(unseen_mist), "with_answers": len(acc)}, "settings": {}, "read": time.strftime("%Y-%m-%d %H:%M")}
    o_base, h_base = out / "ordinary" / "isomer_rank", out / "hidden" / "isomer_rank"
    for name in SETTINGS:
        r = {}
        frames = {}
        for cond in ("ordinary", "hidden", "control"):
            sdir, adir = out / name / cond / "isomer_search", out / name / cond / "isomer_rank_ens"
            df = RD.molecule_readings(sdir, adir, o_base if cond == "ordinary" else h_base, acc, afk)
            df["component_id"] = df.case_id.map(comp)
            df["unseen"] = df.case_id.isin(unseen)
            frames[cond] = df
            log(f"{name}/{cond}: {len(df)} molecules read")
        h, o, c = frames["hidden"], frames["ordinary"], frames["control"]
        checks = {"molecules": {k: len(v) for k, v in frames.items()},
                  "hidden_baseline_places_no_answer": bool((h.rr_baseline == 0).all()), "hidden_baseline_answers_placed": int((h.rr_baseline > 0).sum()),
                  "ordinary_no_generated_answer": bool((~o.retained).all() and (~o.admitted).all() and (o.answer_generated_place.isna()).all()),
                  "searches_complete": {k: bool((v.search_status.isin(["complete", "complete_no_new_proposal", "no_supported_spectra", "no_eligible_seed"])).all())
                                        for k, v in frames.items()},
                  "reach_exact_in_hidden_runs": bool(h.reach_exact.dropna().all())}
        r["checks"] = checks
        r["coverage"] = {"supported": int(h.supported.sum()), "searched": int(h.formulas_searched.gt(0).sum()), "seed_available": int(h.seed_available.sum()),
                         "answer_formula_selected": int(h.answer_formula_selected.fillna(False).sum()), "answers_charged": int(h.answer_charged.sum()),
                         "molecules": len(h)}
        r["mechanism"] = {"all": mechanism(h), "unseen": mechanism(h[h.unseen]), "unseen_by_mist": mechanism(h[h.case_id.isin(unseen_mist)])}  # search recovery on the
        # molecules MIST never saw (section 9.3)
        hm, om = h[h.case_id.isin(unseen_mist)], o[o.case_id.isin(unseen_mist)]
        r["decision"] = {"all": RD.decision(h, o), "unseen": RD.decision(h[h.unseen], o[o.unseen]) if h.unseen.sum() else None,
                         "unseen_by_mist": RD.decision(hm, om) if len(hm) else None}
        r["expected_change"] = {"all": share_change(h, o), "unseen": share_change(h[h.unseen], o[o.unseen]) if h.unseen.sum() else None,
                                "unseen_by_mist": share_change(hm, om) if len(hm) else None}
        r["ordinary"] = {"baseline": hits(o, "place_baseline"), "treatment": hits(o, "place"), "change": o.change.value_counts().to_dict(),
                         "unseen": {"baseline": hits(o[o.unseen], "place_baseline"), "treatment": hits(o[o.unseen], "place")}}
        r["hidden"] = {"treatment": hits(h, "place"), "unseen": hits(h[h.unseen], "place")}
        r["curve"] = curve_readings(out / name / "hidden" / "isomer_rank_ens", out / name / "ordinary" / "isomer_rank_ens", h, o, acc)
        r["control"] = {"mechanism": mechanism(c), "against_the_treatment": control_vs_treatment(c, h)}
        r["plausibility"] = {cond: {"generated_in_first_25": int(df.generated_in_top.sum()), "with_a_new_small_ring": int(df.generated_in_top_new_small_ring.sum()),
                                    "with_a_novel_environment": int(df.generated_in_top_novel_environments.sum()),
                                    "admitted_with_a_new_small_ring": int(df.admitted_new_small_ring.sum())} for cond, df in frames.items()}
        r["cost"] = {cond: search_costs(out / name / cond / "isomer_search") for cond in frames}
        r["seeds_refused"] = S1._seeds_refused(out / name / "hidden" / "isomer_search")
        doc["settings"][name] = r
        for cond, df in frames.items():
            df.to_parquet(out / name / f"readings_{cond}.parquet", index=False)  # the payload: one row per molecule
    doc["seconds"] = round(time.time() - t0, 1)
    record.write_text(json.dumps(doc, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")
    log(f"wrote {record}")
    return doc
