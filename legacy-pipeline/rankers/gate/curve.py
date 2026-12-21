"""The beta curve of fix 2 (results/rankers/gate/README.md; predict/prior.py): the spectral export (trees on the declared
feature subset, its documentation prior in meta.prior) read at every beta of a grid with exactly the served formula,
margin + beta x prior (predict.prior.PriorModel: the margin and the prior computed once per table, then
predict.prior.adjusted per beta), against the current recipe's export, over the same molecules.

  dev    tier 1's tables of the scope (plain, regrouped with the counts kept and resampled), the dev molecules of
         --keep-ids (GLACIER-clean by default; the final slice is never read): per beta the realistic readings
         (rankers.realistic.realistic: class 1 over refs >= 1, class 2 over would-be A and B, the two regrouped
         tables) of both models, the paired differences and the expected board delta at p2B 0, 0.1, 0.2 and 0.3 (the
         regrouped term the mean of the two tables; joint bootstrap); and beta's choice by the rule
         (results/rankers/gate/rules.md: the highest board delta at p2B 0.2, a tie at four decimals to the smaller beta)
  tier2  the stacked run's own tier-2 out-of-fold margins (rankers/stack.py --save-oof) plus beta x prior, per beta: the
         tier-2 out-of-fold class 1, class 2 and 20/40/40 and the regrouped lists' class 2 (information: the training
         tier's own taste for the prior)
  casmi  the CASMI 2022 new molecules' table (rankers/casmidiag/read_casmi.py's CasmiTier), per beta the groups' MRR and
         the paired difference against the current recipe's served read; appended to that set's reads.log (--log)

  .venv/bin/python -I rankers/gate/curve.py dev --spectral spectral_top300=build/rankers/gate/models/rerank_model_spectral_top300.json
  .venv/bin/python -I rankers/gate/curve.py casmi --spectral ... --log "..."
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import benchmark.merge_rerank as MR  # noqa: E402
import rankers.realistic as RL  # noqa: E402
from predict.prior import PriorModel, adjusted, served_model  # noqa: E402
from rankers.common import BUILD, ROOT, RESULTS, dump, git_commit, log, read_ids  # noqa: E402

BETAS = (0.0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)  # results/rankers/gate/rules.md
BASE = "combined3_regroup_top300_poolstruct"  # the current recipe (predict/rerank_model_<BASE>.json)
TOP = 300
CLEAN = BUILD / "regroup" / "dev_glacier_clean.txt"
OUT = RESULTS / "gate"
VARIANT = "A"


def spectral(spec: str) -> tuple[str, PriorModel, list[str], dict]:
    """(label, the export wrapped at beta 0 over its variant's columns, its scorers, its file and md5)."""
    from predict.rerank import FEATURES, TreeModel
    from predict.scorers import load
    label, path = spec.split("=", 1)
    m = TreeModel.read(path)
    scorers = list(m.doc.get("meta", {}).get("scorers", []))
    feats = tuple(FEATURES) + tuple(c for s in scorers for c in load(s).columns)
    pm = served_model(m, feats, {"prior_beta": 0.0})
    if not isinstance(pm, PriorModel) or pm.prior is None:
        raise SystemExit(f"{path}: not an export with a documentation prior (meta.prior)")
    p = Path(path) if Path(path).is_absolute() else ROOT / path
    return label, pm, scorers, {"model": str(p.relative_to(ROOT)), "md5": hashlib.md5(p.read_bytes()).hexdigest(), "prior": pm.prior.cfg}


def parts(pm: PriorModel, t) -> tuple[np.ndarray, np.ndarray]:
    X = t.matrix(pm.features)
    return pm.margin(X), pm.prior_values(X)


def beta_name(b: float) -> str:
    return f"beta {b:g}"


def dev(a) -> dict:
    from rankers import scope as SC
    from rankers.stack import StackTier, restrict
    SC.use_metric_keys()
    label, pm, scorers, rec = spectral(a.spectral)
    base, bscorers = SC.model_of(a.base)
    if sorted(bscorers) != sorted(scorers):
        log(f"the base reads {bscorers}, the spectral export {scorers}: the tables are loaded with both")
    keep = read_ids(a.keep_ids)
    allsc = list(dict.fromkeys(scorers + bscorers))
    tabs = {"plain": StackTier(1, False, allsc, top=TOP), "kept": StackTier(1, True, allsc, top=TOP),
            "resampled": StackTier(1, True, allsc, variant="resample", top=TOP)}
    tabs = {k: restrict(t, keep) for k, t in tabs.items()}
    t0 = time.time()
    sp = {k: parts(pm, t) for k, t in tabs.items()}
    bs = {k: base.raw(t.matrix(base.features)).astype(np.float64) for k, t in tabs.items()}
    log(f"margins of both models on the three tables ({time.time() - t0:.0f} s)")
    rr = {k: MR.rr_by_condition(t, MR.order_key(t, bs[k], VARIANT)) for k, t in tabs.items()}
    t1, t1r, t1s = tabs["plain"], tabs["kept"], tabs["resampled"]
    dmask, rmask, smask = RL.dev_mask(t1.ids), RL.dev_mask(t1r.ids), RL.dev_mask(t1s.ids)
    masks = RL.group_masks(t1.ids)
    doc = {"spectral": {"label": label, **rec, "scorers": scorers}, "base": {"label": a.base, **SC.model_record(a.base), "scorers": bscorers},
           "keep_ids": a.keep_ids, "set": RL.DEV_NOTE, "final_slice_md5": RL.final_slice_info()["md5"], "scope": TOP, "betas": list(a.betas),
           "git_commit": git_commit(), "curve": {}}
    for b in a.betas:
        name = beta_name(b)
        r = {k: MR.rr_by_condition(t, MR.order_key(t, adjusted(sp[k][0], sp[k][1], b), VARIANT)) for k, t in tabs.items()}
        res = RL.realistic({name: r["plain"], "base": rr["plain"]}, t1.ids, masks, dmask, {name: r["kept"]["class2"], "base": rr["kept"]["class2"]}, t1r.ids, rmask,
                           [(name, "base")], RL.DEV_NOTE, {name: r["resampled"]["class2"], "base": rr["resampled"]["class2"]}, t1s.ids, smask)
        doc["curve"][f"{b:g}"] = res
        bd = res["expected_board_mean"][f"{name} - base"]
        log(f"{name}: board at p2B 0.2 {bd['0.2']['delta']:+.4f} {bd['0.2']['ci95']}")
    doc["choice"] = choose(doc)
    if a.tier2_oof:
        doc["tier2_out_of_fold"] = tier2(pm, scorers, a.tier2_oof, keep, a.betas)
    doc["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return doc


def choose(doc: dict) -> dict:
    """The rule's beta: the highest board delta at p2B 0.2 (the regrouped term the mean of the two tables), a tie at four
    decimals to the smaller beta."""
    rows = []
    for b, res in doc["curve"].items():
        bd = res["expected_board_mean"][f"{beta_name(float(b))} - base"]["0.2"]
        rows.append((round(bd["delta"], 4), -float(b), b))
    best = max(rows)
    return {"beta": float(best[2]), "board_p2B_0.2": best[0], "rule": "argmax of the board delta at p2B 0.2 over the grid; a tie at four decimals to the smaller beta"}


def tier2(pm: PriorModel, scorers: list[str], oof_path: str, keep, betas) -> dict:
    """The tier-2 out-of-fold reading of the spectral model plus beta x prior: the stacked run's out-of-fold margins
    (rankers/stack.py --save-oof: oof_margins_<label>.parquet) and the prior's columns of the tier-2 tables."""
    from predict.rerank import FEATURES
    from rankers import scope as SC
    SC.use_metric_keys()  # the scope's metric keys for the one-guess-per-key rule
    m = pd.read_parquet(oof_path)
    m["molecule_id"] = m["molecule_id"].astype(str)
    out = {"file": str(Path(oof_path)), "betas": {}}
    cols = list(pm.prior.columns)
    if any(c not in FEATURES for c in cols):
        raise SystemExit("the prior reads a scorer column: the tier-2 reading needs the score tables")
    tables = {"plain": "t2_top300", "retier": "t2_retier_resample_top300"}
    for table, name in tables.items():
        mt = m[m["table"] == table]
        if mt.empty:
            continue
        df = pd.read_parquet(BUILD.parent / "merge" / f"rerank_{name}.parquet", columns=["condition", "molecule_id", "candidate_key", "position", "is_answer", *cols])
        df["molecule_id"] = df["molecule_id"].astype(str)
        df = df[df["molecule_id"].isin(keep)] if keep is not None else df
        df = df.merge(mt[["condition", "molecule_id", "candidate_key", "margin"]], on=["condition", "molecule_id", "candidate_key"], how="inner")
        ids = np.array(sorted(df["molecule_id"].unique()))
        code = pd.Series(np.arange(len(ids)), index=ids)
        t = SimpleNamespace(ids=ids, mol=code.reindex(df["molecule_id"]).to_numpy(np.int64), cond=df["condition"].to_numpy(), n=len(df),
                            position=df["position"].to_numpy(np.int64), y=df["is_answer"].to_numpy(bool), keys=df["candidate_key"].astype(str).to_numpy(object))
        t.cond_code = np.array([MR.CONDITIONS.index(c) for c in t.cond], np.int64)
        t.group = t.cond_code * len(ids) + t.mol
        t.metric_key = MR.candidate_metric_keys(t.keys)
        prior = pm.prior.values(df[cols].to_numpy(np.float64))
        for b in betas:
            rr = MR.rr_by_condition(t, MR.order_key(t, adjusted(df["margin"].to_numpy(np.float64), prior, b), VARIANT))
            rec = out["betas"].setdefault(f"{b:g}", {})
            if table == "plain":
                rec["plain"] = {c: MR.r4(v.mean()) for c, v in rr.items()} | {"20/40/40": MR.r4(MR.mix(rr, "mostly new (20/40/40)").mean()), "n": len(ids)}
            else:
                rec["regrouped_lists_class2"] = {"mrr": MR.r4(rr["class2"].mean()), "n": len(ids)}
    return out


def casmi(a) -> dict:
    from rankers import scope as SC
    from rankers.casmidiag import RESULTS as C_RESULTS, new_ids
    from rankers.casmidiag.read_casmi import CONDITION, POOLSTRUCT, S1, CasmiTier, groups_of, reading, served_rr, use_metric_keys
    label, pm, scorers, rec = spectral(a.spectral)
    use_metric_keys()
    ids = np.array(sorted(new_ids()))
    t = CasmiTier(scorers)
    margin, prior = parts(pm, t)
    groups = groups_of(ids)
    controls = {c: served_rr(c, ids) for c in (S1, POOLSTRUCT)}
    doc = {"spectral": {"label": label, **rec, "scorers": scorers}, "table_rows": int(t.n), "molecules": len(ids), "groups": {g: int(k.sum()) for g, k in groups.items()},
           "controls": {c: f"{c}_served.per_molecule.csv" for c in controls}, "betas": list(a.betas), "git_commit": git_commit(), "curve": {}}
    for b in a.betas:
        rr = MR.rr_by_condition(t, MR.order_key(t, adjusted(margin, prior, b), VARIANT))[CONDITION]
        doc["curve"][f"{b:g}"] = {"readings": {g: reading(rr, k) for g, k in groups.items()},
                                  "paired": {f"minus {c} (served)": {g: MR.paired(rr[k], srr[k], ids[k]) for g, k in groups.items() if k.sum() >= 2}
                                             for c, srr in controls.items()}}
        log(f"casmi {beta_name(b)}: new {doc['curve'][f'{b:g}']['readings']['new']['mrr']}")
    doc["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    name = a.name
    (C_RESULTS / f"{name}.json").write_text(json.dumps(doc, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    (C_RESULTS / f"{name}.md").write_text(casmi_markdown(doc, name))
    if a.log:
        from rankers.casmidiag import READS_LOG
        line = (f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}\t{doc['git_commit']}\t{a.log} (table read: {label} at beta "
                f"{', '.join(f'{b:g}' for b in a.betas)})\tresults/benchmark/casmi2022/{name}.{{json,md}}\n")
        with open(READS_LOG, "a") as f:
            f.write(line)
    return doc


def fmt(d) -> str:
    return f"{d['difference']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"


def dev_markdown(doc: dict) -> str:
    s = doc["spectral"]
    L = [f"# The beta curve on the dev set (rankers/gate/curve.py dev, commit {doc['git_commit']})", "",
         f"Spectral export `{s['model']}` (md5 `{s['md5']}`, scorers {', '.join(s['scorers'])}; prior {json.dumps(s['prior']['weights'])}) at each beta, "
         f"score = margin + beta x prior, against the current recipe `{doc['base']['model']}` (md5 `{doc['base']['md5']}`); {doc['set']}, "
         f"molecules of {doc['keep_ids']}, S4's first {doc['scope']}.", "",
         "| beta | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped, kept | regrouped, resampled |", "|---|---|---|---|---|---|"]
    first = next(iter(doc["curve"].values()))
    sets = (RL.CLASS1, RL.CLASS2A, RL.CLASS2B, RL.REGROUPED, RL.REGROUPED_RESAMPLED)
    L.append("| current recipe | " + " | ".join(str(first["mrr"][x]["base"]["mrr"]) for x in sets) + " |")
    for b, res in doc["curve"].items():
        L.append(f"| {b} | " + " | ".join(str(res["mrr"][x][beta_name(float(b))]["mrr"]) for x in sets) + " |")
    L += ["", "Paired against the current recipe (spectral at beta minus current), and the expected board delta (regrouped term the mean of the two "
          "tables; p1 0.19, p2A 0.28; joint bootstrap 95 %):", "",
          "| beta | class 1, refs >= 1 | would-be A | would-be B (plain) | regrouped, kept | regrouped, resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for b, res in doc["curve"].items():
        k = f"{beta_name(float(b))} - base"
        p, bd = res["paired"][k], res["expected_board_mean"][k]
        L.append(f"| {b} | " + " | ".join(fmt(p[x]) for x in sets) + " | " + " | ".join(fmt({"difference": bd[q]["delta"], "ci95": bd[q]["ci95"]}) for q in ("0", "0.1", "0.2", "0.3")) + " |")
    n = first["n"]
    L += ["", "n: " + ", ".join(f"{x} {n[x]}" for x in sets) + ".", "",
          f"**The rule's beta:** {doc['choice']['beta']:g} (board at p2B 0.2 {doc['choice']['board_p2B_0.2']:+.4f}; {doc['choice']['rule']}).", ""]
    if "tier2_out_of_fold" in doc:
        L += ["Tier 2 out of fold (the stacked run's own folds; information):", "", "| beta | class1 | class2 | 20/40/40 | regrouped lists, class2 |", "|---|---|---|---|---|"]
        for b, r in doc["tier2_out_of_fold"]["betas"].items():
            p = r.get("plain", {})
            L.append(f"| {b} | {p.get('class1')} | {p.get('class2')} | {p.get('20/40/40')} | {r.get('regrouped_lists_class2', {}).get('mrr')} |")
        L.append("")
    return "\n".join(L)


def casmi_markdown(doc: dict, name: str) -> str:
    from rankers.casmidiag.read_casmi import POOLSTRUCT
    s = doc["spectral"]
    gs = ("new", "would-be A", "would-be B", "AnalytiCon", "eMolecules")
    L = [f"# CASMI 2022: the beta curve `{name}` (rankers/gate/curve.py casmi, commit {doc['git_commit']})", "",
         f"Spectral export `{s['model']}` (md5 `{s['md5']}`) at each beta on the {doc['molecules']} new molecules' table, paired against the "
         f"current recipe's served read ({POOLSTRUCT}). Information: no beta is chosen here.", "",
         "| beta | " + " | ".join(f"{g} (n {doc['groups'][g]})" for g in gs) + " | " + " | ".join(f"{g} minus current" for g in gs[:3]) + " |",
         "|---|" + "---|" * (len(gs) + 3)]
    for b, r in doc["curve"].items():
        p = r["paired"][f"minus {POOLSTRUCT} (served)"]
        L.append(f"| {b} | " + " | ".join(str(r["readings"][g]["mrr"]) for g in gs) + " | " + " | ".join(fmt(p[g]) for g in gs[:3]) + " |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("dev", "casmi"))
    ap.add_argument("--spectral", required=True, metavar="LABEL=PATH")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--keep-ids", default=str(CLEAN))
    ap.add_argument("--betas", type=float, nargs="+", default=list(BETAS))
    ap.add_argument("--tier2-oof", default=None, help="the stacked run's oof_margins_<label>.parquet (dev only)")
    ap.add_argument("--name", default=None, help="the record's stem (dev: results/rankers/gate/<name>; casmi: results/benchmark/casmi2022/<name>)")
    ap.add_argument("--log", default=None, help="casmi: append the read to the CASMI reads.log with these words")
    a = ap.parse_args()
    if a.what == "dev":
        doc = dev(a)
        name = a.name or "curve_dev"
        dump(doc, OUT / f"{name}.json")
        (OUT / f"{name}.md").write_text(dev_markdown(doc))
        print(dev_markdown(doc))
    else:
        a.name = a.name or "gate_curve"
        casmi(a)


if __name__ == "__main__":
    main()
