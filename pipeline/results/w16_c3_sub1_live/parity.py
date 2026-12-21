"""Live-versus-offline parity of the placer's episode features and outputs (CPU, 0 CU).

Reads the live stage's debug tables (`debug_dir` of a parity bundle config; one live run per condition and dataset
over `make_dev_subset.py`'s trees) and the offline Phase-2 episode table (`cands_p2_reach_scored.parquet` or
`cands_p2_twohop_scored.parquet` of the Big 1C branch, filtered to the same molecules and condition), and reports per
feature and source, over the (molecule, key) rows present in both: n, max |live - offline|, median, and the share
within 1e-4. Also: key-set overlap of the known top-5 and of the generated rows, query-feature differences, and the
model's output on the OFFLINE episode features through the live code path (`features.collate` + the checkpoint +
`placement.place`) against `train.predict` on the same rows (a code-path check: must be 0).

    .venv/bin/python -I pipeline/results/w16_c3_sub1_live/parity.py --tag p8 --episodes p2_reach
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

from pipeline.c3_placer import schema as S  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

OFFLINE = Path("/home/dean/mass-spec-4-045659-w16-big1c-c3-placer/build/w16_big1c_c3_placer")
TWOHOP_SYM = Path("/home/dean/mass-spec-4-045659-w16-big1b-sym-pools/build/w16_big1b_sym_pools/twohop_sym_pools_dev23.parquet")
TWOHOP_FIELDS = ("formula_llr", "gen_h1_z", "gen_h2", "parent_modcos", "parent_n_matched", "n_routes", "min_parent_rank",
                 "edit_hops")
HERE = Path(__file__).resolve().parent
FEATS = ("glacier_v2", "flare_v1", "flare_v2", "iceberg_bf", "ranker_z", "sp_neural", "w13c1_h2", "w13c1_h1_bce",
         "anacross_pot", "formula_llr", "prior", "lib_sim", "parent_modcos", "parent_n_matched", "n_routes",
         "min_parent_rank")
QFEATS = ("promoted", "known_spectral_margin", "top1_spectral_vs_prior_gap", "top1_formula_prob", "n_known_isomers",
          "max_parent_modcos", "n_novel", "log_neutral_mass", "n_spectra", "has_pos", "has_neg", "max_lib_sim",
          "adduct", "instrument", "ce_bucket")


def _num(s: pd.Series) -> np.ndarray:
    return pd.to_numeric(s, errors="coerce").to_numpy(np.float64)


def compare(live_c: pd.DataFrame, off_c: pd.DataFrame) -> dict:
    out: dict = {}
    for src_kind, lm, om in (("known", ~live_c.is_novel.astype(bool), ~off_c.is_novel.astype(bool)),
                             ("generated", live_c.is_novel.astype(bool), off_c.is_novel.astype(bool))):
        l = live_c[lm.to_numpy()].drop_duplicates(["molecule_id", "key"])
        o = off_c[om.to_numpy()].drop_duplicates(["molecule_id", "key"])
        m = l.merge(o, on=["molecule_id", "key"], suffixes=("_live", "_off"))
        rec = {"rows_live": int(len(l)), "rows_offline": int(len(o)), "rows_both": int(len(m)), "features": {}}
        for f in FEATS:
            if f"{f}_live" not in m or f"{f}_off" not in m:
                continue
            a, b = _num(m[f"{f}_live"]), _num(m[f"{f}_off"])
            both = np.isfinite(a) & np.isfinite(b)
            d = np.abs(a[both] - b[both])
            rec["features"][f] = {"n_both_finite": int(both.sum()), "live_only": int((np.isfinite(a) & ~np.isfinite(b)).sum()),
                                  "offline_only": int((~np.isfinite(a) & np.isfinite(b)).sum()),
                                  "max_abs": float(d.max()) if len(d) else None,
                                  "median_abs": float(np.median(d)) if len(d) else None,
                                  "share_within_1e-4": float((d < 1e-4).mean()) if len(d) else None}
        out[src_kind] = rec
    return out


def twohop_pool_parity(root: Path, man: dict, cond: str, suffix: str) -> dict:
    """Live generator rows (before the episode cap) against the offline Big 1B-SYM Top-25 of the same condition."""
    ids = sorted({m for v in man["molecules"].values() for m in v})
    off = pd.read_parquet(TWOHOP_SYM, columns=["molecule_id", "condition", "gen_rank", "in_top25", "key", *TWOHOP_FIELDS],
                          filters=[("molecule_id", "in", ids), ("condition", "==", cond), ("in_top25", "==", True)])
    lv = []
    for ds in man["molecules"]:
        f = root / cond / ds / ("debug" if suffix == "reach" else f"debug_{suffix}") / "plugin_rows.parquet"
        if f.is_file():
            lv.append(pd.read_parquet(f))
    if not lv:
        return {}
    live = pd.concat(lv, ignore_index=True)
    live = live[live.source == "twohop"]
    per, diffs = [], {f: [] for f in TWOHOP_FIELDS}
    for mid in ids:
        L = live[live.molecule_id == mid].sort_values("gen_rank")
        O = off[off.molecule_id == mid].sort_values("gen_rank")
        lk, ok_ = L.key.tolist(), O.key.tolist()
        per.append({"molecule_id": mid, "live": len(lk), "offline": len(ok_), "same_order": lk == ok_,
                    "overlap25": len(set(lk) & set(ok_)), "overlap12": len(set(lk[:12]) & set(ok_[:12]))})
        m = L.merge(O, on="key", suffixes=("_live", "_off"))
        for f in TWOHOP_FIELDS:
            diffs[f] += list(np.abs(_num(m[f"{f}_live"]) - _num(m[f"{f}_off"])))
    return {"per_molecule": per, "rows_live": int(len(live)), "rows_offline": int(len(off)),
            "same_order_molecules": int(sum(p["same_order"] for p in per)),
            "fields_max_abs": {f: (float(np.nanmax(v)) if len(v) else None) for f, v in diffs.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="p8")
    ap.add_argument("--episodes", default="p2_reach", choices=("p2_reach", "p2_twohop"))
    ap.add_argument("--checkpoint", default=str(OUT / "w16_c3_sub1_live" / "c3_placer_gpu_p2_reach.pt"))
    ap.add_argument("--suffix", default="reach", help="the live run's debug directory: debug (reach) or debug_<suffix>")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    root = OUT / "w16_c3_sub1_live" / f"dev_{a.tag}"
    man = json.loads((root / "manifest.json").read_text())
    ids = sorted({m for v in man["molecules"].values() for m in v})
    flt = [("molecule_id", "in", ids)]
    off_c = pd.read_parquet(OFFLINE / f"cands_{a.episodes}_scored.parquet", filters=flt)
    off_q = pd.read_parquet(OFFLINE / f"queries_{a.episodes}.parquet", filters=flt)
    report: dict = {"tag": a.tag, "episodes": a.episodes, "molecules": man["molecules"], "conditions": {}}
    from pipeline.c3_placer import features as FE
    from pipeline.c3_placer import model as M
    from pipeline.c3_placer import train as T

    model, _ = M.load_checkpoint(a.checkpoint)
    for cond in man["conditions"]:
        lc, lq = [], []
        for ds in man["molecules"]:
            d = root / cond / ds / ("debug" if a.suffix == "reach" else f"debug_{a.suffix}")
            if (d / "cands.parquet").is_file():
                lc.append(pd.read_parquet(d / "cands.parquet"))
                lq.append(pd.read_parquet(d / "queries.parquet"))
        if not lc:
            continue
        live_c, live_q = pd.concat(lc, ignore_index=True), pd.concat(lq, ignore_index=True)
        oc = off_c[off_c.episode_id.str.endswith(":" + cond)]
        oq = off_q[off_q.condition == cond]
        rec = {"features": compare(live_c, oc)}
        # Set overlap per molecule.
        sets = []
        for mid in sorted(set(live_c.molecule_id)):
            L, O = live_c[live_c.molecule_id == mid], oc[oc.molecule_id == mid]
            lk, ok_ = set(L.loc[~L.is_novel.astype(bool), "key"]), set(O.loc[~O.is_novel.astype(bool), "key"])
            ln, on = set(L.loc[L.is_novel.astype(bool), "key"]), set(O.loc[O.is_novel.astype(bool), "key"])
            lt = list(L.loc[~L.is_novel.astype(bool)].sort_values("slot").key)
            ot = list(O.loc[~O.is_novel.astype(bool)].sort_values("slot").key)
            sets.append({"molecule_id": mid, "known_top5_same_order": lt == ot, "known_jaccard": len(lk & ok_) / max(1, len(lk | ok_)),
                         "generated_live": len(ln), "generated_offline": len(on), "generated_both": len(ln & on),
                         "answer_in_live_generated": bool(cond.startswith("B") and any(
                             k in set(json.loads(oq.loc[oq.molecule_id == mid, "truth_json"].iloc[0])) for k in ln))
                         if len(oq[oq.molecule_id == mid]) else None})
        rec["sets"] = sets
        # Query features.
        qd = {}
        lq2 = live_q.assign(molecule_id=live_q.episode_id.str.split(":").str[1]).set_index("molecule_id")
        oq2 = oq.set_index("molecule_id")
        com = sorted(set(lq2.index) & set(oq2.index))
        for f in QFEATS:
            if f in ("adduct", "instrument"):
                qd[f] = {"equal": int(sum(str(lq2.at[m, f]) == str(oq2.at[m, f]) for m in com)), "n": len(com)}
            else:
                dd = [abs(float(lq2.at[m, f]) - float(oq2.at[m, f])) for m in com]
                qd[f] = {"max_abs": float(np.nanmax(dd)) if dd else None, "n": len(com)}
        rec["query_features"] = qd
        # Code-path check on the offline features: live collate+model vs train.predict.
        p_tr, a_tr = T.predict(model, oq, oc)
        import torch

        with torch.no_grad():
            b = FE.collate(oq, oc)
            o = model(b)
            p_live = torch.softmax(o["logits"], -1)[:, 1:].numpy()
            a_live = torch.sigmoid(o["admit"]).numpy()
        md = max(float(np.max(np.abs(p_live[i, :len(b["keys"][i])] - p_tr[e]))) for i, e in enumerate(b["episode_id"]))
        rec["code_path_offline_features"] = {"max_abs_prob": md, "max_abs_admit": float(np.max(np.abs(
            a_live - np.array([a_tr[e] for e in b["episode_id"]]))))}
        # Model outputs on live features vs offline features, for episodes whose candidate sets coincide.
        same = [s_["molecule_id"] for s_ in sets if s_["known_top5_same_order"]
                and s_["generated_live"] == s_["generated_offline"] == s_["generated_both"]]
        rec["episodes_with_identical_sets"] = same
        pl = {(r.molecule_id, r.key): r.p_live for r in live_c.itertuples()}
        po = {}
        for i, e in enumerate(b["episode_id"]):
            mid = e.split(":")[1]
            for k, p in zip(b["keys"][i], p_live[i]):
                po[(mid, k)] = float(p)
        dp = [abs(pl[x] - po[x]) for x in pl if x in po and x[0] in set(same)]
        rec["p_novel_live_vs_offline_features"] = {"n": len(dp), "max_abs": float(max(dp)) if dp else None}
        if a.episodes == "p2_twohop":
            rec["twohop_pool"] = twohop_pool_parity(root, man, cond, a.suffix)
        report["conditions"][cond] = rec
    dst = Path(a.out) if a.out else HERE / f"parity_{a.tag}_{a.episodes}_{a.suffix}.json"
    dst.write_text(json.dumps(report, indent=1, default=float) + "\n")
    print(json.dumps({c: {"features": {k: {f: (v["max_abs"], v["share_within_1e-4"]) for f, v in r["features"][k]["features"].items()}
                                       for k in r["features"]}, "code_path": r["code_path_offline_features"]}
                      for c, r in report["conditions"].items()}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
