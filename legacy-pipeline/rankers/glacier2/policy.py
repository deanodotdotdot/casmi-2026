"""The pre-registered reads of glacier2's energy policy and adduct handling (results/rankers/glacier2/README.md, "The
rules"): within-molecule contrasts between settings of the same model on the same spectra and candidates.

Each molecule: its class-2 list at the submitted scope (build/merge/rerank_t<tier>_top300.parquet, S4's first 300; the
first 100, GLACIER's scope G in S1), the answer and its first `--rivals` same-composition rivals there in S4's order (the
answer must be in the first 100 with at least one rival). Per setting, each read spectrum's cosine with each candidate
(predict.scorers.glacier2._scorer.spectrum_cosine), the molecule's value the mean over its read spectra, and the answer's
within-group AUC (rivals below + half the ties) and top-1. Molecules are kept where every setting gives the answer and
at least one rival a value, so the settings are paired. Intervals: 2,000 bootstrap resamples over molecules, seed 0.

Sets: (a) the GLACIER-clean tier-2 molecules (build/rankers/regroup/dev_glacier_clean.txt); (b) every tier-1 dev molecule
(build/rankers/regroup/dev_all.txt: tier 1 without the final slice, which is never read), unclean ones included.

  --stage energy   the H family and [M+Na]+ spectra that list an energy; every policy of glacier2's POLICIES
  --stage adducts  at --policy: the negative family (N direct / shift) and [M+K]+ (K direct / na), every comparable
                   spectrum of the family (those listing no energy at the policy's fallback)

  .venv/bin/python -I rankers/glacier2/policy.py --stage energy --out results/rankers/glacier2/policy_energy.json
  .venv/bin/python -I rankers/glacier2/policy.py --stage adducts --policy fixed35 --out results/rankers/glacier2/policy_adducts.json
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.common import BUILD, candidate_table, dump, git_commit, log, raw_rows, read_ids  # noqa: E402

OUT_BUILD = BUILD / "glacier2"
CLEAN = ROOT / "build" / "rankers" / "regroup" / "dev_glacier_clean.txt"
DEV = ROOT / "build" / "rankers" / "regroup" / "dev_all.txt"
SETS = {"a": (2, CLEAN, "GLACIER-clean tier-2 molecules"), "b": (1, DEV, "tier-1 dev molecules, unclean included (leaky in level, not in the contrast)")}
BOOT, SEED = 2000, 0


def groups(tier: int, ids: set, g: int, rivals: int) -> list[tuple[str, list[str]]]:
    from rankers import scope as SC
    d = candidate_table(tier, False, ["condition", "molecule_id", "candidate_key", "position", "composition", "is_answer"], None, 300)
    d = d[(d["condition"] == "class2") & (d["position"] <= g) & d["molecule_id"].isin(ids)].sort_values(["molecule_id", "position"])
    smiles = SC.key_smiles(tier, False, None, 300)
    out = []
    for mid, x in d.groupby("molecule_id", sort=True):
        ans = x[x["is_answer"]]
        if ans.empty or not isinstance(ans["composition"].iloc[0], str):
            continue
        comp = ans["composition"].iloc[0]
        riv = x[(x["composition"] == comp) & ~x["is_answer"]].head(rivals)
        if riv.empty:
            continue
        out.append((mid, [smiles[ans["candidate_key"].iloc[0]]] + [smiles[k] for k in riv["candidate_key"]]))
    return out


def auc_top1(v: np.ndarray) -> tuple[float, float] | None:
    if np.isnan(v[0]):
        return None
    r = v[1:][~np.isnan(v[1:])]
    if len(r) == 0:
        return None
    return float(np.mean((v[0] > r) + 0.5 * (v[0] == r))), float(v[0] > r.max())


def boot_mean(x: np.ndarray, rng) -> list[float]:
    idx = rng.integers(0, len(x), (BOOT, len(x)))
    m = x[idx].mean(axis=1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def summarise(per: dict[str, dict[str, tuple]], base: str | None) -> dict:
    """per[setting][molecule] = (auc, top1, answer cos, rival mean cos): the paired summary over the molecules every
    setting has, each setting's mean AUC with its interval, and its paired AUC difference against `base`."""
    common = sorted(set.intersection(*[set(v) for v in per.values()])) if per else []
    doc = {"molecules": len(common), "settings": {}}
    if not common:
        return doc
    arr = {s: np.array([per[s][m] for m in common]) for s in per}
    for s, a in arr.items():
        rng = np.random.default_rng(SEED)
        d = {"auc": round(float(a[:, 0].mean()), 4), "auc_ci": boot_mean(a[:, 0], rng), "top1": round(float(a[:, 1].mean()), 4),
             "cos_answer": round(float(a[:, 2].mean()), 4), "cos_rivals": round(float(a[:, 3].mean()), 4)}
        if base is not None and s != base and base in arr:
            diff = a[:, 0] - arr[base][:, 0]
            d["auc_minus_" + base] = round(float(diff.mean()), 4)
            d["auc_minus_" + base + "_ci"] = boot_mean(diff, np.random.default_rng(SEED))
        doc["settings"][s] = d
    return doc


def paired(per: dict, a: str, b: str) -> dict:
    common = sorted(set(per[a]) & set(per[b]))
    if not common:
        return {"molecules": 0}
    diff = np.array([per[a][m][0] - per[b][m][0] for m in common])
    return {"molecules": len(common), "auc_difference": round(float(diff.mean()), 4), "ci": boot_mean(diff, np.random.default_rng(SEED))}


def read_set(name: str, settings: dict, families: set, need_energy: bool, sc, rivals: int, g: int, by_adduct: bool, log=log, limit: int | None = None) -> tuple:
    """settings: name -> (policy, k_mode, n_mode). Returns (per-setting per-molecule readings, the long table)."""
    from predict.scorers.glacier2 import _scorer as S
    tier, idfile, _ = SETS[name]
    ids = read_ids(idfile)
    grp = groups(tier, ids, g, rivals)
    if limit:
        grp = grp[:limit]
    rows = raw_rows(tier)
    meta = None
    if tier == 2:
        m = pd.read_parquet(ROOT / "build" / "benchmark" / "tier2_meta.parquet", columns=["spectrum_id", "instrument_class"])
        meta = dict(zip(m["spectrum_id"], m["instrument_class"]))
    plans = []
    for mid, sm in grp:
        r = rows.get(mid)
        if r is None or len(r) == 0:
            continue
        r = r[[S.FAMILY.get(a) in families for a in r["adduct"]]]
        if need_energy:
            r = r[[len(S.energy_list(ev)) > 0 for ev in r["collision_energy_ev"]]]
        if len(r) == 0:
            continue
        r = r.reset_index(drop=True)
        plans.append((mid, sm, r))
    log(f"set {name}: {len(grp):,} molecules with the answer in a simulated group, {len(plans):,} with read spectra")
    sp_of = {}
    pairs = []
    for mid, sm, r in plans:
        for st, (pol, km, nm) in settings.items():
            sps = S.spectra_of(r, pol, km, nm, families)
            sp_of[(mid, st)] = sps
            pairs += [(s, sp.label, e) for s in sm for sp in sps for e in sp.energies]
    t = time.time()
    sc.simulate(pairs, log)
    log(f"set {name}: simulations done ({time.time() - t:.0f} s)")
    per = {st: {} for st in settings}
    sub = {}  # secondary readings: by family / adduct / instrument class
    long = []
    for mid, sm, r in plans:
        for st, (pol, km, nm) in settings.items():
            sps = sp_of[(mid, st)]
            if not sps:
                continue
            labels_ad = [r["adduct"].iloc[sp.row] for sp in sps]
            inst = [meta.get(r["spectrum_id"].iloc[sp.row], "?") if meta else "timsTOF" for sp in sps]
            cos = np.array([[S.spectrum_cosine(sp, [sc.base.sims[(s, sp.label, e)] for e in sp.energies], pol) for sp in sps] for s in sm])
            fam = np.array([sp.family for sp in sps])
            v = np.array([np.nanmean(row) if not np.isnan(row).all() else np.nan for row in cos])
            res = auc_top1(v)
            if res is not None:
                rv = v[1:][~np.isnan(v[1:])]
                per[st][mid] = (res[0], res[1], float(v[0]), float(rv.mean()))
            keys = [("family", f) for f in sorted(set(fam.tolist()))]
            if by_adduct:
                keys += [("adduct", a) for a in sorted(set(labels_ad))]
            if meta:
                keys += [("instrument_class", c) for c in sorted(set(inst))]
            for kind, val in keys:
                mask = np.array([(fam[j] if kind == "family" else labels_ad[j] if kind == "adduct" else inst[j]) == val for j in range(len(sps))])
                c = np.where(mask[None, :], cos, np.nan)
                vv = np.array([np.nanmean(row) if not np.isnan(row).all() else np.nan for row in c])
                rr = auc_top1(vv)
                if rr is not None:
                    rv = vv[1:][~np.isnan(vv[1:])]
                    sub.setdefault(f"{kind}={val}", {}).setdefault(st, {})[mid] = (rr[0], rr[1], float(vv[0]), float(rv.mean()))
            long.append({"set": name, "molecule_id": mid, "setting": st, "n_spectra": len(sps), "n_candidates": len(sm),
                         "auc": None if res is None else res[0], "top1": None if res is None else res[1]})
    return per, sub, pd.DataFrame(long), len(grp), len(plans)


def markdown(doc: dict) -> str:
    lines = [f"# glacier2 policy read: {doc['stage']}", "", f"Code {doc['git_commit']}; {doc['seconds']} s; simulations made {doc['simulations']:,}.", ""]
    for name, d in doc["sets"].items():
        lines += [f"## Set ({name}): {d['description']}", "", f"{d['molecules_with_group']:,} molecules with the answer in a simulated group, "
                  f"{d['molecules_read']:,} with read spectra, {d['primary']['molecules']:,} paired.", ""]
        base = doc.get("base")
        lines += ["| setting | mean AUC [95 %] | top-1 | answer cos | rivals cos | AUC - " + (base or "") + " [95 %] |", "|---|---|---|---|---|---|"]
        for s, v in d["primary"]["settings"].items():
            dd = f"{v['auc_minus_' + base]:+.4f} [{v['auc_minus_' + base + '_ci'][0]:+.4f}, {v['auc_minus_' + base + '_ci'][1]:+.4f}]" if base and ("auc_minus_" + base) in v else ""
            lines.append(f"| {s} | {v['auc']:.4f} [{v['auc_ci'][0]:.4f}, {v['auc_ci'][1]:.4f}] | {v['top1']:.3f} | {v['cos_answer']:.3f} | {v['cos_rivals']:.3f} | {dd} |")
        lines.append("")
        for k, sub in d["secondary"].items():
            if not sub["settings"]:
                continue
            lines += [f"Secondary, {k} ({sub['molecules']} paired): " + "; ".join(f"{s} {v['auc']:.4f}" for s, v in sub["settings"].items()), ""]
        for k, v in d.get("pairs", {}).items():
            lines.append(f"Paired {k}: {v}")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=("energy", "adducts"), required=True)
    ap.add_argument("--policy", default="fixed35", help="adducts: the energy policy chosen by the energy rule")
    ap.add_argument("--sets", nargs="+", default=["a", "b"], choices=list(SETS))
    ap.add_argument("--rivals", type=int, default=9)
    ap.add_argument("--glacier-top", type=int, default=100)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="the first N molecules of each set (a smoke run)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from predict.scorers import Context
    from predict.scorers.glacier._scorer import GlacierScorer
    from predict.scorers.glacier2 import _scorer as S
    t0 = time.time()
    sc = S.Glacier2Scorer(base=GlacierScorer())
    sc.prepare(Context("benchmark", processes=a.threads, log=log))
    if a.stage == "energy":
        settings = {p: (p, "off", "off") for p in S.POLICIES}
        families, need_energy, base, by_adduct = {"H", "Na"}, True, "fixed35", False
    else:
        settings = {"N_direct": (a.policy, "off", "direct"), "N_shift": (a.policy, "off", "shift"),
                    "K_direct": (a.policy, "direct", "off"), "K_na": (a.policy, "na", "off")}
        families, need_energy, base, by_adduct = {"N", "K"}, False, None, True
    doc = {"stage": a.stage, "policy": a.policy if a.stage == "adducts" else None, "base": base, "rivals": a.rivals, "glacier_top": a.glacier_top,
           "boot": BOOT, "seed": SEED, "git_commit": git_commit(), "sets": {}}
    OUT_BUILD.mkdir(parents=True, exist_ok=True)
    for name in a.sets:
        if a.stage == "energy":
            per, sub, long, ng, nr = read_set(name, settings, families, need_energy, sc, a.rivals, a.glacier_top, by_adduct, limit=a.limit)
            d = {"description": SETS[name][2], "molecules_with_group": ng, "molecules_read": nr, "primary": summarise(per, base),
                 "secondary": {k: summarise(v, base) for k, v in sorted(sub.items())}}
        else:
            d = {"description": SETS[name][2], "families": {}}
            per_all, sub_all, longs = {}, {}, []
            for fam, sts in (("N", ("N_direct", "N_shift")), ("K", ("K_direct", "K_na"))):
                per, sub, long, ng, nr = read_set(name, {s: settings[s] for s in sts}, {fam}, False, sc, a.rivals, a.glacier_top, True, limit=a.limit)
                d["families"][fam] = {"molecules_with_group": ng, "molecules_read": nr, "primary": summarise(per, None),
                                      "secondary": {k: summarise(v, None) for k, v in sorted(sub.items())}, "pairs": {f"{sts[1]} - {sts[0]}": paired(per, sts[1], sts[0])}}
                longs.append(long)
            long = pd.concat(longs, ignore_index=True)
            d["molecules_with_group"] = max(v["molecules_with_group"] for v in d["families"].values())
            d["molecules_read"] = sum(v["molecules_read"] for v in d["families"].values())
            d["primary"] = {"molecules": sum(v["primary"]["molecules"] for v in d["families"].values()),
                            "settings": {s: v for f in d["families"].values() for s, v in f["primary"]["settings"].items()}}
            d["secondary"] = {f"{fam}:{k}": v for fam, f in d["families"].items() for k, v in f["secondary"].items()}
            d["pairs"] = {k: v for f in d["families"].values() for k, v in f["pairs"].items()}
        long.to_parquet(OUT_BUILD / f"policy_{a.stage}_{name}{f'_limit{a.limit}' if a.limit else ''}.parquet", index=False)
        doc["sets"][name] = d
        log(f"set {name}: " + "; ".join(f"{s} {v['auc']:.4f}" for s, v in d["primary"]["settings"].items()))
    doc["simulations"] = sc.timing["simulations"]
    doc["simulate_s"] = round(sc.timing["simulate_s"], 1)
    doc["seconds"] = round(time.time() - t0, 1)
    dump(doc, Path(a.out))
    Path(a.out).with_suffix(".md").write_text(markdown(doc))
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
