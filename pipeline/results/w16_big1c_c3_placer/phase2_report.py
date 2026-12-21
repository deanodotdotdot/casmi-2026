"""Phase 2 episode report (CPU, 0 CU): per-tag counts (episodes, candidate rows, rows per source, answer in the set
per condition and per source), the source-symmetry guard, the leakage audit, protected-key overlap of generated rows,
and the Cond A vs Class 3 symmetry AUC of every generated source's per-episode features, with and without answer rows.

    .venv/bin/python -I pipeline/results/w16_big1c_c3_placer/phase2_report.py p2_reach p2_twohop p2_full
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.c3_placer import episodes as EP  # noqa: E402
from pipeline.c3_placer import schema as S  # noqa: E402
from pipeline.evaluation import identity  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_DIR = OUT / "w16_big1c_c3_placer"
AUC_FEATURES = {"denovo": ("log_p_editor", "editor_beam_rank", "formula_llr"),
                "twohop": ("gen_h1_z", "gen_h2", "parent_modcos", "n_routes", "min_parent_rank", "edit_hops"),
                "reach1hop": ("sp_neural", "glacier_v2", "flare_v2", "parent_modcos", "ranker_z")}


def auc(a: np.ndarray, b: np.ndarray) -> float | None:
    """P(a > b) + 0.5 P(a == b) (Mann-Whitney), a = Class 3 values, b = Cond A values."""
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not len(a) or not len(b):
        return None
    r = pd.Series(np.r_[a, b]).rank().to_numpy()
    return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def symmetry(q: pd.DataFrame, c: pd.DataFrame) -> dict:
    cond = q.set_index("episode_id")["condition"]
    out = {}
    for src, feats in AUC_FEATURES.items():
        g0 = c[c.source == src]
        if not len(g0):
            continue
        res = {}
        for lab, g in (("with_answers", g0), ("without_answers", g0[~g0.is_truth.astype(bool)])):
            per = g.groupby("episode_id")
            tab = pd.DataFrame({f: pd.to_numeric(g[f], errors="coerce").groupby(g.episode_id).mean()
                                for f in feats if f in g.columns})
            tab["n_rows"] = per.size()
            tab = tab.reindex(q.episode_id)
            tab["n_rows"] = tab["n_rows"].fillna(0)
            tab["cond"] = tab.index.map(cond)
            a_side = tab[tab.cond.isin(S.IN_DB_CONDITIONS)]
            r = {}
            for b in S.CLASS3_CONDITIONS:
                bs = tab[tab.cond == b]
                r[b] = {f: auc(bs[f].to_numpy(float), a_side[f].to_numpy(float)) for f in [*feats, "n_rows"] if f in tab}
            res[lab] = r
        vals = [abs(v - 0.5) + 0.5 for r in res.values() for d in r.values() for v in d.values() if v is not None]
        res["max_auc_folded"] = max(vals) if vals else None
        out[src] = res
    return out


def main(tags: list[str]) -> int:
    protected = set(identity.load_protected(ROOT / "legacy-pipeline/benchmark/frozen")["keys"])
    rep = {}
    for tag in tags:
        q = pd.read_parquet(OUT_DIR / f"queries_{tag}.parquet")
        c = pd.read_parquet(OUT_DIR / f"cands_{tag}.parquet")
        c, sym = EP.check_source_symmetry(q, c)
        q = EP.refresh_query_counts(q, c)
        audit = EP.leakage_audit(q, c)
        c["cond"] = c.episode_id.map(q.set_index("episode_id")["condition"])
        nov = c[c.is_novel.astype(bool)]
        t = nov[nov.is_truth.astype(bool)]
        by_cond = {}
        for cd in S.CONDITIONS:
            qq = q[q.condition == cd]
            tt = t[t.cond == cd]
            by_cond[cd] = {"episodes": int(len(qq)), "truth_in_known": int(qq.truth_in_known.sum()),
                           "truth_in_generated": int(qq.truth_in_novel.sum()),
                           **{f"truth_in_{s}": int(tt[tt.source == s].episode_id.nunique())
                              for s in sorted(set(nov.source))},
                           "mean_generated_rows": float(nov[nov.cond == cd].groupby("episode_id").size()
                                                        .reindex(qq.episode_id).fillna(0).mean())}
        # Answers only a later source brings (net-new over one-hop, then over one-hop + two-hop).
        tk = t.groupby("episode_id").source.agg(set)
        net = {}
        for cd in S.CLASS3_CONDITIONS:
            e = tk[tk.index.map(q.set_index("episode_id")["condition"]) == cd]
            net[cd] = {"twohop_not_reach": int(sum(("twohop" in s) and ("reach1hop" not in s) for s in e)),
                       "denovo_not_reach_twohop": int(sum(("denovo" in s) and not ({"reach1hop", "twohop"} & s) for s in e))}
        rep[tag] = {"episodes": int(len(q)), "candidate_rows": int(len(c)),
                    "rows_by_source": {k: int(v) for k, v in c.source.value_counts().items()},
                    "source_symmetry": sym, "leakage_violations": audit["violations"],
                    "mask_presence_answer_vs_other": audit["mask_presence_answer_vs_other"],
                    "protected_generated_keys": int(len(set(nov.key) & protected)),
                    "by_condition": by_cond, "net_new_answers": net, "symmetry_auc": symmetry(q, c)}
        print(tag, json.dumps({k: rep[tag][k] for k in ("episodes", "candidate_rows", "rows_by_source",
                                                        "protected_generated_keys", "net_new_answers")}))
        for cd, v in by_cond.items():
            print("  ", cd, v)
        for src, v in rep[tag]["symmetry_auc"].items():
            print("   AUC", src, "max folded", round(v["max_auc_folded"], 4))
    (HERE / "phase2_episode_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["p2_reach", "p2_twohop", "p2_full"]))
