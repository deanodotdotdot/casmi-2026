"""Live anchor verification of the C3Placer on the dev trees (Enveda natural products, TIMS Bench plant standards).

For every tree under build/w16_c3_sub1_live/dev_<tag>/ (A_noref, B_tier3a) it reads the live run's debug tables
(debug_<suffix>/: the episode rows, the live model's probabilities and admit score, the pre-placer list) and applies
each model's deployment policies to the SAME live episode tables: the run's own model (rescored, checked equal to
the run's probabilities) and, for the one-hop model, the same episodes without the two-hop rows (exactly the
offline `p2_reach` episode: its query table differs from `p2_twohop` only in `n_novel`, which `collate` recomputes). The base is the live list before
the placer: the w15_0492_anacross ranking of the tree (the placer is the last stage, so the option-off output is
this list). Molecules with no episode are unchanged under every policy (difference 0).

It also checks that the policy the run shipped reproduces the run's own final list exactly (final_json).
The answer keys come from the tree's emulate.json (`exclude_parent` = the answer's ik14, folds 0 to 4 only).
Joint = (Cond A + Cond B) / 2 per molecule. No CASMI, no external check, no held-out molecule.

  .venv/bin/python -I pipeline/results/w16_c3_sub1_live/verify_live.py --tag v1 --suffix r13 \
      --model twohop_v2=build/w16_c3_sub1_live/c3_placer_gpu_p2_twohop_v2.pt \
      --model reach_v2=build/w16_c3_sub1_live/c3_placer_gpu_p2_reach_v2.pt:twohop \
      --out pipeline/results/w16_c3_sub1_live/verify_v1.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.c3_placer import features as FE  # noqa: E402
from pipeline.c3_placer import model as M  # noqa: E402
from pipeline.c3_placer import placement as P  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

CONDITIONS = ("A_noref", "B_tier3a")


def predict(model, q: pd.DataFrame, c: pd.DataFrame) -> dict[str, tuple[dict[str, float], float]]:
    """episode_id -> ({key: joint probability}, admit probability), as live_stage computes them."""
    import torch

    if not len(q):
        return {}
    with torch.no_grad():
        b = FE.collate(q, c)
        out = model(b)
        prob = torch.softmax(out["logits"], -1)[:, 1:].numpy().astype(np.float64)
        adm = torch.sigmoid(out["admit"]).numpy().astype(np.float64)
    return {e: ({k: float(p) for k, p in zip(b["keys"][i], prob[i, :len(b["keys"][i])])}, float(adm[i]))
            for i, e in enumerate(b["episode_id"])}


def tree_rows(d: Path, suffix: str, models: dict[str, dict], shipped: str) -> tuple[list[dict], dict]:
    """Per molecule: the base reading and every (model, policy) variant on the same live episode tables. A model
    with `drop` sources sees the episode without those rows (the offline source filter; `n_novel` is recomputed)."""
    emu = json.loads((d / "emulate.json").read_text())
    ranked = pd.read_parquet(d / f"isomer_rank_{suffix}" / "ranked.parquet", columns=["molecule_id", "rank", "key"])
    out_list = {m: g.sort_values("rank")["key"].astype(str).tolist() for m, g in ranked.groupby("molecule_id")}
    dbg = d / f"debug_{suffix}"
    q = pd.read_parquet(dbg / "queries.parquet") if (dbg / "queries.parquet").is_file() else pd.DataFrame()
    c = pd.read_parquet(dbg / "cands.parquet") if (dbg / "cands.parquet").is_file() else pd.DataFrame()
    preds, checks = {}, {}
    for mname, m in models.items():
        cc = c[~c["source"].isin(m["drop"])] if len(c) and m["drop"] else c
        preds[mname] = predict(m["model"], q, cc)
        if not m["drop"] and len(c):  # rescoring the run's own model must give the run's probabilities
            live = {(e, str(k)): p for e, k, p in zip(c["episode_id"], c["key"], c["p_live"]) if np.isfinite(p)}
            re_ = {(e, k): p for e, (pr, _) in preds[mname].items() for k, p in pr.items()}
            checks[f"{mname}_max_abs_prob_vs_live"] = max([abs(re_[x] - v) for x, v in live.items()] or [0.0])
    variants = [(f"{mn}:{pn}", mn, pol) for mn, m in models.items() for pn, pol in m["policies"].items()]
    by_ep = {e: g for e, g in c.groupby("episode_id")} if len(c) else {}
    rows = []
    seen = set()
    for r in q.itertuples(index=False):
        mid = r.episode_id.split(":", 1)[1]
        seen.add(mid)
        truth = set(emu[mid]["exclude_parent"])
        base = json.loads(r.base_json)
        g = by_ep[r.episode_id]
        rec = {"molecule_id": mid, "episode": True, "rank_base": P.rank_of(base, truth), "mrr_base": P.mrr(base, truth),
               "answer_generated": bool(truth & set(g.loc[g["is_novel"].astype(bool), "key"].astype(str))),
               "answer_source": ",".join(sorted(set(g.loc[g["key"].astype(str).isin(truth) & g["is_novel"].astype(bool),
                                                          "source"].astype(str))))}
        for vname, mn, pol in variants:
            gm = g[~g["source"].isin(models[mn]["drop"])]
            nov = gm.loc[gm["is_novel"].astype(bool), "key"].astype(str).tolist()
            probs, adm = preds[mn][r.episode_id]
            fin = P.place(base, probs, nov, pol, promoted_keys=json.loads(r.promoted_json), p_admit=adm)
            if pol.mode == "rank23_strict":
                P.assert_rank1_locked(base, fin)
            rec[f"mrr_{vname}"] = P.mrr(fin, truth)
            rec[f"rank_{vname}"] = P.rank_of(fin, truth)
            rec[f"moved_{vname}"] = fin != base[:len(fin)]
            if vname == shipped:
                live_fin = json.loads(r.final_json)
                rec["shipped_matches_run"] = fin == live_fin[:len(fin)]
                rec["output_top_matches_run"] = out_list.get(mid, [])[:len(fin)] == fin
        rows.append(rec)
    for mid, spec in emu.items():  # molecules without an episode: the placer leaves them as the base
        if mid in seen:
            continue
        truth = set(spec["exclude_parent"])
        lst = out_list.get(mid, [])
        rec = {"molecule_id": mid, "episode": False, "rank_base": P.rank_of(lst, truth), "mrr_base": P.mrr(lst, truth)}
        for vname, _, _ in variants:
            rec[f"mrr_{vname}"], rec[f"rank_{vname}"], rec[f"moved_{vname}"] = rec["mrr_base"], rec["rank_base"], False
        rows.append(rec)
    return rows, checks


def summarize(df: pd.DataFrame, names: list[str]) -> dict:
    out = {"n": int(len(df)), "n_episodes": int(df["episode"].sum()), "mrr_base": round(float(df["mrr_base"].mean()), 6)}
    for n in names:
        diff = (df[f"mrr_{n}"] - df["mrr_base"]).to_numpy()
        mean, lo, hi = P.paired_cluster_bootstrap(diff, df["molecule_id"].tolist())
        out[n] = {"mrr": round(float(df[f"mrr_{n}"].mean()), 6), "diff": round(float(mean), 6),
                  "ci95": [round(float(lo), 6), round(float(hi), 6)],
                  "molecules_moved": int(df[f"moved_{n}"].sum()),
                  "rank1_lost": int(((df["rank_base"] == 1) & (df[f"rank_{n}"] != 1)).sum()),
                  "rank1_gained": int(((df["rank_base"] != 1) & (df[f"rank_{n}"] == 1)).sum()),
                  "better": int((diff > 1e-12).sum()), "worse": int((diff < -1e-12).sum())}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--suffix", default="r13")
    ap.add_argument("--model", action="append", required=True,
                    help="NAME=CHECKPOINT[:DROP_SOURCE,...]; e.g. twohop_v2=...p2_twohop_v2.pt reach_v2=...p2_reach_v2.pt:twohop")
    ap.add_argument("--rules", default="rank13_cal,rank23_strict")
    ap.add_argument("--shipped", default="twohop_v2:rank13_cal", help="the variant the live run used (checked)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    models: dict[str, dict] = {}
    for spec in a.model:
        name, rest = spec.split("=", 1)
        ck, _, drop = rest.partition(":")
        mdl, meta = M.load_checkpoint(ck)
        mdl.eval()
        models[name] = {"model": mdl, "checkpoint": ck, "drop": [x for x in drop.split(",") if x],
                        "policies": {r: P.Policy(**meta["deploy_policies"][r]["policy"]) for r in a.rules.split(",")}}
    names = [f"{mn}:{pn}" for mn, m in models.items() for pn in m["policies"]]
    root = OUT / "w16_c3_sub1_live" / f"dev_{a.tag}"
    per: dict[str, pd.DataFrame] = {}
    checks: dict[str, float] = {}
    for cond in CONDITIONS:
        for d in sorted((root / cond).iterdir()):
            if (d / f"isomer_rank_{a.suffix}" / "ranked.parquet").is_file():
                rows, ck = tree_rows(d, a.suffix, models, a.shipped)
                df = pd.DataFrame(rows)
                df["condition"], df["dataset"] = cond, d.name
                per[f"{cond}/{d.name}"] = df
                for k, v in ck.items():
                    checks[k] = max(checks.get(k, 0.0), v)
    allrows = pd.concat(per.values(), ignore_index=True)
    res: dict = {"tag": a.tag, "suffix": a.suffix, "shipped": a.shipped,
                 "models": {k: {"checkpoint": v["checkpoint"], "drop_sources": v["drop"],
                                "policies": {p: x.to_dict() for p, x in v["policies"].items()}} for k, v in models.items()},
                 "trees": {}, "joint": {}, "checks": {}}
    for k, df in per.items():
        res["trees"][k] = summarize(df, names)
    for ds in sorted(allrows["dataset"].unique()):
        sub = allrows[allrows.dataset == ds]
        if set(sub.condition) != set(CONDITIONS):
            continue
        j = sub.groupby("molecule_id")[[f"mrr_{n}" for n in names] + ["mrr_base"]].mean().reset_index()
        j["episode"] = sub.groupby("molecule_id")["episode"].any().to_numpy()
        for n in names:
            j[f"moved_{n}"] = sub.groupby("molecule_id")[f"moved_{n}"].any().to_numpy()
            j[f"rank_{n}"] = 0  # rank-1 counts are reported per condition, not for the joint reading
        j["rank_base"] = 0
        res["joint"][ds] = summarize(j, names)
    ep = allrows[allrows["episode"]]
    res["checks"] = {
        **{k: float(v) for k, v in checks.items()},
        "shipped_variant_reproduces_run_lists": bool(ep.get("shipped_matches_run", pd.Series([True])).fillna(True).all()),
        "stage_output_top_equals_run_lists": bool(ep.get("output_top_matches_run", pd.Series([True])).fillna(True).all()),
    }
    res["per_molecule"] = json.loads(allrows.to_json(orient="records"))
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    show = {k: {n: (v[n]["diff"], v[n]["ci95"], v[n]["rank1_lost"], v[n]["rank1_gained"]) for n in names}
            | {"base": v["mrr_base"], "n": v["n"]}
            for k, v in list(res["trees"].items()) + [(f"joint/{k}", v) for k, v in res["joint"].items()]}
    print(json.dumps(show, indent=1))
    print(json.dumps(res["checks"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
