"""Deliverable 3 (ii): disk / RAM footprint of a full offline 1-step derivative index, by reaction family.

Draws a deterministic random sample of parents from the leak-free parent pool (Tier A U COCONUT minus banned keys,
derivative_recall.load_parent_pool), applies every curated reaction with production product caps
(Reaction.max_products_per_parent), and counts unique products, products whose plain InChIKey block is not an index
key (new entries), and stored bytes per entry (SMILES + 14-byte key + 8-byte formula key). Totals are scaled to the
full pool and to the COCONUT-only pool. Run once with the default caps and once with --max-products 64 (the recall
setting of derivative_recall.py).

Usage: OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_big2_db_coverage/footprint.py [--n 2000]
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import derivative_recall as DR  # noqa: E402

import numpy as np  # noqa: E402

from pipeline.formula import rules  # noqa: E402
from pipeline.formula_to_isomer import virtual_np_grounded as VNG  # noqa: E402

G: dict = {}


def work(chunk: list[tuple[str, str, bool]]) -> list[dict]:
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    out = []
    cap = G["cap"]
    for pk, psmi, pcoco in chunk:
        m = VNG._prepare_parent_mol(psmi)
        if m is None:
            continue
        cnt = VNG._mol_neutral_counts(m)
        if cnt is None:
            continue
        rec = {"coco": pcoco, "fam": defaultdict(list)}
        for r in DR.RXNS:
            tc = cnt + np.asarray(r.delta, dtype=np.int64)
            if (tc < 0).any() or (tc > rules.KEY_MAX).any() or not rules.valid(tc)[0]:
                continue
            prods = VNG.apply_reaction_to_mol(m, r, tc, max_products=cap)
            for ps in prods:
                rec["fam"][DR.family(r)].append((ps, int(rules.pack_keys(tc)[0])))
        out.append(rec)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--max-products", type=int, default=0, help="0 = production caps")
    args = ap.parse_args()
    by_fk, pstats = DR.load_parent_pool()
    pool = [x for v in by_fk.values() for x in v]
    rng = np.random.default_rng(20261207)
    idx = rng.choice(len(pool), size=min(args.n, len(pool)), replace=False)
    sample = [pool[i] for i in idx]
    G["cap"] = args.max_products or None
    chunks = [sample[i:i + 25] for i in range(0, len(sample), 25)]
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    t0 = time.time()
    recs = []
    with ProcessPoolExecutor(max_workers=C.MAX_WORKERS, mp_context=get_context("fork")) as ex:
        for r in ex.map(work, chunks):
            recs.extend(r)
    C.log(f"enumerated {len(recs)} parents in {time.time() - t0:.0f}s")
    ks = C.KeySet()
    fam_tot = defaultdict(int)
    fam_novel = defaultdict(int)
    all_prod: dict[str, int] = {}
    per_parent_all = []
    per_parent_coco = []
    for rec in recs:
        seen = set()
        for f, lst in rec["fam"].items():
            fam_tot[f] += len(lst)
            for ps, fk in lst:
                all_prod.setdefault(ps, fk)
                seen.add(ps)
        per_parent_all.append(len(seen))
        if rec["coco"]:
            per_parent_coco.append(len(seen))
    prods = list(all_prod)
    iks = [DR._plain_ik14(p) for p in prods]
    hit = ks.contains([k or "" for k in iks])
    novel = {p for p, k, h in zip(prods, iks, hit) if k and not h}
    for rec in recs:
        for f, lst in rec["fam"].items():
            fam_novel[f] += sum(1 for ps, _ in lst if ps in novel)
    nbytes = np.mean([len(p) + 14 + 8 for p in novel]) if novel else 0.0
    n_pool = len(pool)
    n_coco = sum(1 for x in pool if x[2])
    novel_rate = len(novel) / max(1, len(prods))
    per_par = float(np.mean(per_parent_all)) if per_parent_all else 0.0
    per_par_c = float(np.mean(per_parent_coco)) if per_parent_coco else 0.0
    est_full = per_par * n_pool * novel_rate
    est_coco = per_par_c * n_coco * novel_rate
    out = {
        "parent_sample": len(recs), "max_products": args.max_products or "production caps",
        "pool_parents": n_pool, "pool_coconut_parents": n_coco,
        "unique_products_in_sample": len(prods), "novel_products_in_sample": len(novel),
        "novel_rate": round(novel_rate, 4), "unique_products_per_parent": round(per_par, 2),
        "unique_products_per_coconut_parent": round(per_par_c, 2),
        "bytes_per_entry_smiles_key_formula": round(float(nbytes), 1),
        "est_novel_entries_full_pool": int(est_full), "est_novel_entries_coconut_only": int(est_coco),
        "est_gb_raw_full_pool": round(est_full * nbytes / 1e9, 2),
        "est_gb_raw_coconut_only": round(est_coco * nbytes / 1e9, 2),
        "note": "upper bound on unique entries: duplicates across parents in the full pool are not removed by the "
                "per-parent scaling; zstd-compressed parquet of SMILES is typically ~3-4x smaller (w14_t21: 3.43 GB "
                "compressed for 25.69M entries)",
        "by_family": {f: {"products_per_parent": round(fam_tot[f] / max(1, len(recs)), 3),
                          "novel_per_parent": round(fam_novel[f] / max(1, len(recs)), 3),
                          "est_novel_entries_full_pool": int(fam_novel[f] / max(1, len(recs)) * n_pool),
                          "est_gb_raw_full_pool": round(fam_novel[f] / max(1, len(recs)) * n_pool * nbytes / 1e9, 3)}
                      for f in sorted(fam_tot)},
        "wall_s": round(time.time() - t0, 1),
    }
    tag = f"cap{args.max_products}" if args.max_products else "prodcaps"
    C.write_json(C.RES_DIR / f"footprint_{tag}.json", out)
    C.log(str({k: v for k, v in out.items() if k != "by_family"}))


if __name__ == "__main__":
    main()
