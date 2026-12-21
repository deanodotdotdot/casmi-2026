"""Step 1 Simulated Class-3 Leave-One-Out Recall Benchmark on Dev Folds 0-4.

STRICT ZERO CASMI LEAKAGE:
  - Evaluates ONLY unseen dev folds 0-4: enveda_natural_products (168), public_natural_products (844),
    timsbench_plant_standards (17). Never reads CASMI 2022 or CASMI 2017.
  - Excludes legacy-pipeline/benchmark/frozen/final_slice_t1.txt (verified 0 overlap).
  - Honest Leave-One-Out masking: masks every molecule's accepted true competition_key(s) out of
    index.arrow known-key exclusion AND out of parent lookup AND out of spectral analogue lookup
    (via hide_noref.parquet).

Outputs:
  pipeline/results/virtual_np/dev_recall_step1.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.formula import rules  # noqa: E402
from pipeline.formula_to_isomer import structures, virtual_np as vnp  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

DEV_CACHE_META = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache/meta.parquet")
EVAL_RUNS = INPUTS / "evaluation_runs"
OUT_JSON = ROOT / "pipeline" / "results" / "virtual_np" / "dev_recall_step1.json"

DEV_NP_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")

# Worker globals (initialized once per spawn worker)
_W_IDX: Index | None = None
_W_CACHE: vnp.ParentLookupCache | None = None


@dataclass(frozen=True)
class _AnaParent:
    """Dev-study parent entry carrying optional analogue-seed provenance alongside index parent metadata."""
    key: str
    smiles: str
    in_coconut: bool
    n_taxa: int
    pmid_count: int
    patent_count: int
    from_analogue: bool = False
    analogue_sim: float = 0.0

    @property
    def pop(self) -> float:
        return float(np.log1p(self.pmid_count + self.patent_count))

    @classmethod
    def from_parent(cls, p: vnp.ParentEntry, *, from_analogue: bool = False, analogue_sim: float = 0.0) -> "_AnaParent":
        return cls(
            key=p.key, smiles=p.smiles, in_coconut=p.in_coconut,
            n_taxa=p.n_taxa, pmid_count=p.pmid_count, patent_count=p.patent_count,
            from_analogue=from_analogue, analogue_sim=analogue_sim,
        )


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    global _W_IDX, _W_CACHE
    _W_IDX = Index()
    _W_CACHE = vnp.ParentLookupCache(_W_IDX, max_parents_cache=128)


def _eval_chunk(args):
    """Evaluate a chunk of molecules at their true formula with detailed per-reaction/parent diagnostics."""
    rows, max_parents, analogue_by_mol = args
    assert _W_CACHE is not None
    by_delta: dict[tuple[int, ...], list[vnp.Reaction]] = {}
    for rxn in vnp.ALL_REACTIONS:
        by_delta.setdefault(rxn.delta, []).append(rxn)

    results = []
    for row in rows:
        t0 = time.perf_counter()
        mid = row["molecule_id"]
        fk = int(row["formula_key"])
        true_keys = set(row["true_keys"])
        target_counts = rules.unpack_keys([fk])[0]
        known_at_f = _W_CACHE.known_keys_at(fk) - true_keys  # LOO: true key is NOT in index!
        ana_map = analogue_by_mol.get(mid, {}) if analogue_by_mol else {}

        # Track per-reaction hits, unique canonical SMILES, and minimum parent rank that hit true key
        rxn_prod_counts = Counter()
        smi_routes: dict[str, list[tuple[str, str, int, bool, float, int, float]]] = {}
        # tuple: (parent_key, rxn_name, parent_rank_idx, from_ana, ana_sim, parent_n_taxa, parent_pop)

        for delta, rxn_list in by_delta.items():
            fk_p = vnp.parent_formula_key(target_counts, delta)
            if fk_p is None:
                continue
            parents = list(_W_CACHE.np_parents_at(fk_p, max_parents))
            # Track original rank among index NP parents (0-based); analogue-only gets rank 9999
            ranked_parents: list[tuple[int, _AnaParent]] = [(i, _AnaParent.from_parent(p)) for i, p in enumerate(parents)]
            if fk_p in ana_map:
                seen_pk = {p.key: i for i, p in enumerate(parents)}
                for ap in ana_map[fk_p]:
                    if ap.key in true_keys:
                        continue
                    if ap.key in seen_pk:
                        idx_p = seen_pk[ap.key]
                        orig = ranked_parents[idx_p][1]
                        ranked_parents[idx_p] = (
                            idx_p,
                            _AnaParent(
                                key=orig.key, smiles=orig.smiles, in_coconut=orig.in_coconut,
                                n_taxa=orig.n_taxa, pmid_count=orig.pmid_count, patent_count=orig.patent_count,
                                from_analogue=True, analogue_sim=max(orig.analogue_sim, ap.analogue_sim),
                            ),
                        )
                    else:
                        ranked_parents.append((9999, ap))
                        seen_pk[ap.key] = len(ranked_parents) - 1

            for p_rank, parent in ranked_parents:
                if parent.key in true_keys:
                    continue
                pmol = vnp._prepare_parent_mol(parent.smiles)
                if pmol is None:
                    continue
                for rxn in rxn_list:
                    prods = vnp.apply_reaction_to_mol(pmol, rxn, target_counts)
                    if not prods:
                        continue
                    rxn_prod_counts[rxn.name] += len(prods)
                    for smi in prods:
                        smi_routes.setdefault(smi, []).append(
                            (parent.key, rxn.name, p_rank, parent.from_analogue, parent.analogue_sim, parent.n_taxa, parent.pop)
                        )

        # Fast two-pass deduplication: plain_ik14 first (~0.24 ms/smi), then capped TautomerEnumerator(64)
        # only when needed (plus exact structures.competition_key verification on any match!).
        from rdkit import Chem
        from rdkit.Chem.MolStandardize import rdMolStandardize
        te64 = rdMolStandardize.TautomerEnumerator()
        te64.SetMaxTautomers(64)
        te64.SetMaxTransforms(64)

        by_plain: dict[str, tuple[str, list]] = {}
        for smi in sorted(smi_routes):
            pik = vnp._plain_ik14(smi)
            if pik is None or pik in known_at_f:
                continue
            if pik not in by_plain:
                by_plain[pik] = (smi, list(smi_routes[smi]))
            else:
                by_plain[pik][1].extend(smi_routes[smi])

        # Rank plain_ik14 entries first; run fast key check on top 600 + any plain_ik14 matching true_plain_keys
        true_plain = set(row["true_plain_keys"])
        ranked_p = sorted(
            by_plain.items(),
            key=lambda kv: (
                -(1 if any(r[3] for r in kv[1][1]) else 0),
                -round(max((r[4] for r in kv[1][1]), default=0.0), 6),
                -len({r[0] for r in kv[1][1]}),
                -len({(r[0], r[1]) for r in kv[1][1]}),
                -max((r[5] for r in kv[1][1]), default=0),
                -round(max((r[6] for r in kv[1][1]), default=0.0), 6),
                kv[0],
            ),
        )
        by_key = {}
        for rank_i, (pik, (smi, rlist)) in enumerate(ranked_p):
            if pik in true_keys or pik in true_plain:
                ck = structures.competition_key(smi)
                if ck is None:
                    continue
            elif rank_i < 600:
                m = Chem.MolFromSmiles(smi)
                if m is None:
                    continue
                Chem.RemoveStereochemistry(m)
                try:
                    ck = Chem.MolToInchiKey(te64.Canonicalize(m))[:14] or pik
                except Exception:
                    ck = pik
                if ck in true_keys:
                    ck = structures.competition_key(smi)
                    if ck is None:
                        continue
            else:
                ck = pik
            if ck in known_at_f:
                continue
            cur = by_key.get(ck)
            if cur is None:
                by_key[ck] = list(rlist)
            else:
                cur.extend(rlist)

        # Rank virtual keys deterministically to check recall at cap K
        ranked_keys = []
        for ck, rlist in by_key.items():
            # Index-only stats
            idx_routes = [r for r in rlist if r[2] < 9999]
            n_parents_all = len({r[0] for r in rlist})
            n_routes_all = len({(r[0], r[1]) for r in rlist})
            from_ana = any(r[3] for r in rlist)
            ana_sim = max((r[4] for r in rlist), default=0.0)
            max_taxa = max((r[5] for r in rlist), default=0)
            max_pop = max((r[6] for r in rlist), default=0.0)
            ranked_keys.append((
                ck,
                -(1 if from_ana else 0), -round(ana_sim, 6),
                -n_parents_all, -n_routes_all, -max_taxa, -round(max_pop, 6), ck,
            ))
        ranked_keys.sort(key=lambda x: x[1:])
        key_order_all = [x[0] for x in ranked_keys]

        # Also rank index-only keys (ignoring analogue-only routes)
        idx_ranked = []
        for ck, rlist in by_key.items():
            idx_r = [r for r in rlist if r[2] < 9999]
            if not idx_r:
                continue
            n_p = len({r[0] for r in idx_r})
            n_rt = len({(r[0], r[1]) for r in idx_r})
            mt = max(r[5] for r in idx_r)
            mp = max(r[6] for r in idx_r)
            idx_ranked.append((ck, -n_p, -n_rt, -mt, -round(mp, 6), ck))
        idx_ranked.sort(key=lambda x: x[1:])
        key_order_idx = [x[0] for x in idx_ranked]

        hit_all = False
        hit_idx = False
        hit_rxns_idx: list[str] = []
        hit_rxns_all: list[str] = []
        min_parent_rank_idx = None
        true_rank_idx = None
        true_rank_all = None
        true_n_parents_idx = 0
        true_n_routes_idx = 0
        hit_rxn_min_prank: dict[str, int] = {}

        for tk in true_keys:
            if tk in by_key:
                hit_all = True
                rlist = by_key[tk]
                hit_rxns_all = sorted({r[1] for r in rlist})
                idx_r = [r for r in rlist if r[2] < 9999]
                if idx_r:
                    hit_idx = True
                    hit_rxns_idx = sorted({r[1] for r in idx_r})
                    min_parent_rank_idx = min(r[2] for r in idx_r)
                    true_n_parents_idx = len({r[0] for r in idx_r})
                    true_n_routes_idx = len({(r[0], r[1]) for r in idx_r})
                    for r in idx_r:
                        prev = hit_rxn_min_prank.get(r[1])
                        if prev is None or r[2] < prev:
                            hit_rxn_min_prank[r[1]] = r[2]
                if tk in key_order_all:
                    pos_a = key_order_all.index(tk) + 1
                    true_rank_all = pos_a if true_rank_all is None else min(true_rank_all, pos_a)
                if tk in key_order_idx:
                    pos_i = key_order_idx.index(tk) + 1
                    true_rank_idx = pos_i if true_rank_idx is None else min(true_rank_idx, pos_i)

        dt = time.perf_counter() - t0
        results.append({
            "molecule_id": mid,
            "dataset": row["dataset"],
            "exact_mass": row["exact_mass"],
            "true_fr": row["true_fr"],
            "n_virtual_idx": len(key_order_idx),
            "n_virtual_all": len(key_order_all),
            "hit_idx": hit_idx,
            "hit_all": hit_all,
            "hit_rxns_idx": hit_rxns_idx,
            "hit_rxns_all": hit_rxns_all,
            "hit_rxn_min_prank": hit_rxn_min_prank,
            "min_parent_rank_idx": min_parent_rank_idx,
            "true_rank_idx": true_rank_idx,
            "true_rank_all": true_rank_all,
            "true_n_parents_idx": true_n_parents_idx,
            "true_n_routes_idx": true_n_routes_idx,
            "rxn_prod_counts": dict(rxn_prod_counts),
            "wall_s": dt,
        })
    return results


def build_analogue_seeds(dev_rows: list[dict], sim_min: float = 0.65) -> tuple[dict[str, dict[int, list[_AnaParent]]], float]:
    """Run AnalogueIndex with hide_noref.parquet (honest LOO: own spectra hidden) to collect
    high-similarity reference library analogues grouped by (molecule_id -> formula_key -> _AnaParent)."""
    from clean.adducts import norm_adduct
    from pipeline.isomer_rank import analogue as ana_mod
    from pipeline.isomer_rank.reference import Reference
    t0 = time.time()
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    aidx = ana_mod.AnalogueIndex(ref)
    st = pq.read_table(INPUTS / "isomer_rank" / "analogue" / "structures.parquet", columns=["molecule_key", "smiles"]).to_pandas()
    key_to_smi = dict(zip(st["molecule_key"].tolist(), st["smiles"].tolist()))
    print(f"[analogue] Built AnalogueIndex in {time.time()-t0:.1f}s ({len(key_to_smi):,} structures)", flush=True)

    # Pre-cache key -> (formula_key, smiles) lazily
    key_fk_cache: dict[str, tuple[int, str] | None] = {}
    out: dict[str, dict[int, list[_AnaParent]]] = {}

    by_ds: dict[str, list[dict]] = defaultdict(list)
    for r in dev_rows:
        by_ds[r["dataset"]].append(r)

    t_search = time.time()
    for ds, rows in by_ds.items():
        mids = sorted(r["molecule_id"] for r in rows)
        spec_path = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        hide_path = EVAL_RUNS / ds / "up_to_3_spectra" / "hide_noref.parquet"
        sdf = pq.read_table(
            spec_path,
            columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
            filters=[("molecule_id", "in", mids)],
        ).to_pandas()
        sdf["adduct"] = [norm_adduct(a) for a in sdf["adduct"].tolist()]
        mol_specs = ana_mod.molecule_spectra(sdf)
        hidden_by_mol, _ = ana_mod.read_hide(hide_path, ref, mids)
        found = aidx.find(mol_specs, hidden_by_mol, processes=16)
        for mid in mids:
            al = found.get(mid)
            if al is None or len(al.key) == 0:
                continue
            by_fk: dict[int, list[_AnaParent]] = {}
            for ak, cos_v, ent_v in zip(al.key, al.cos, al.ent):
                ak_s = str(ak)
                sim = float(max(cos_v, ent_v))
                if float(cos_v) < sim_min and float(ent_v) < sim_min:
                    continue
                if ak_s not in key_fk_cache:
                    smi = key_to_smi.get(ak_s)
                    if not smi:
                        key_fk_cache[ak_s] = None
                    else:
                        f = structures.neutral_form(smi)
                        key_fk_cache[ak_s] = (f.formula_key, f.smiles) if (f.drop is None and f.smiles) else None
                info = key_fk_cache[ak_s]
                if info is None:
                    continue
                fk_a, smi_a = info
                by_fk.setdefault(fk_a, []).append(
                    _AnaParent(
                        key=ak_s, smiles=smi_a, in_coconut=False, n_taxa=0, pmid_count=0, patent_count=0,
                        from_analogue=True, analogue_sim=sim,
                    )
                )
            if by_fk:
                out[mid] = by_fk
    dt_search = time.time() - t_search
    print(f"[analogue] Searched {len(dev_rows)} dev molecules in {dt_search:.1f}s ({len(out)} have sim>={sim_min} analogues)", flush=True)
    return out, dt_search


def main() -> None:
    t0 = time.time()
    meta = pq.read_table(DEV_CACHE_META).to_pandas()
    assert not any("casmi" in str(d).lower() for d in meta["dataset"].unique())
    dev04 = meta[meta["fold"] != "external_check"].copy()
    frozen = set((ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt").read_text().split())
    assert len(set(dev04["molecule_id"]) & frozen) == 0

    # Load all dev04 NP molecules with their true answer keys, true formula_key, and formula_rank
    dev_rows = []
    for ds in DEV_NP_DATASETS:
        mids = set(dev04[dev04["dataset"] == ds]["molecule_id"])
        ans = catalog.answers(ds)
        sub = ans[ans["case_id"].isin(mids)].copy()
        # Load baseline formula_rank scores for FR1 / Top-3 / Top-5 analysis
        fr_path = EVAL_RUNS / ds / "up_to_3_spectra" / "formula_rank" / "scores.parquet"
        fr_tbl = pq.read_table(fr_path, columns=["molecule_id", "formula_key", "llr"]).to_pandas()
        fr_tbl = fr_tbl[fr_tbl["molecule_id"].isin(mids) & np.isfinite(fr_tbl["llr"])].copy()
        fr_tbl["fr"] = fr_tbl.groupby("molecule_id", sort=False).cumcount() + 1
        fr_map = dict(zip(zip(fr_tbl["molecule_id"], fr_tbl["formula_key"].astype(np.uint64)), fr_tbl["fr"]))

        for cid, grp in sub.groupby("case_id", sort=False):
            smi = grp["answer_smiles"].iloc[0]
            f = structures.neutral_form(smi)
            if f.drop is not None:
                continue
            fk = int(f.formula_key)
            dev_rows.append({
                "molecule_id": cid,
                "dataset": ds,
                "smiles": smi,
                "true_keys": sorted(set(grp["metric_key"].tolist())),
                "true_plain_keys": sorted(set(grp["plain_ik14"].tolist())),
                "formula_key": fk,
                "exact_mass": float(grp["exact_mass"].iloc[0]),
                "true_fr": int(fr_map.get((cid, np.uint64(fk)), 999999)),
            })

    print(f"Loaded {len(dev_rows)} dev04 NP molecules across {DEV_NP_DATASETS}", flush=True)

    # Build LOO analogue seeds (hide_noref)
    ana_seeds, ana_search_s = build_analogue_seeds(dev_rows, sim_min=0.65)

    # Parallel evaluation across 24 spawn workers with max_parents=50 (allows exact post-hoc curve for <=50!)
    from multiprocessing import get_context
    n_workers = min(24, os.cpu_count() or 1)
    chunk_size = max(1, (len(dev_rows) + n_workers * 4 - 1) // (n_workers * 4))
    chunks = [dev_rows[i:i + chunk_size] for i in range(0, len(dev_rows), chunk_size)]
    print(f"Running {len(vnp.ALL_REACTIONS)} SMIRKS reactions x max_parents=50 on {len(dev_rows)} mols ({len(chunks)} chunks, {n_workers} spawn workers)...", flush=True)

    t_gen = time.time()
    all_res = []
    done_ch = 0
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=get_context("spawn"), initializer=_init_worker) as ex:
        futs = [ex.submit(_eval_chunk, (ch, 50, {r["molecule_id"]: ana_seeds.get(r["molecule_id"], {}) for r in ch})) for ch in chunks]
        for fut in as_completed(futs):
            all_res.extend(fut.result())
            done_ch += 1
            if done_ch % 15 == 0 or done_ch == len(chunks):
                print(f"  done {done_ch}/{len(chunks)} chunks ({len(all_res)}/{len(dev_rows)} mols) in {time.time()-t_gen:.1f}s", flush=True)
    gen_wall = time.time() - t_gen
    df = pd.DataFrame(all_res)

    # Summaries
    def summarize_slice(sub: pd.DataFrame, label: str) -> dict:
        n = len(sub)
        out = {
            "n": n,
            "oracle_F_recall_idx": round(float(sub["hit_idx"].mean()), 4),
            "oracle_F_hits_idx": int(sub["hit_idx"].sum()),
            "oracle_F_recall_with_ana": round(float(sub["hit_all"].mean()), 4),
            "oracle_F_hits_with_ana": int(sub["hit_all"].sum()),
            "mean_virtual_idx": round(float(sub["n_virtual_idx"].mean()), 1),
            "median_virtual_idx": round(float(sub["n_virtual_idx"].median()), 1),
            "mean_wall_s_1cpu": round(float(sub["wall_s"].mean()), 3),
            "median_wall_s_1cpu": round(float(sub["wall_s"].median()), 3),
        }
        for k in (1, 3, 5, 10):
            h_idx = ((sub["hit_idx"]) & (sub["true_fr"] <= k)).sum()
            h_all = ((sub["hit_all"]) & (sub["true_fr"] <= k)).sum()
            out[f"FR_top{k}_recall_idx"] = round(float(h_idx / n), 4)
            out[f"FR_top{k}_recall_with_ana"] = round(float(h_all / n), 4)
        for p_cap in (5, 10, 15, 20, 30, 50):
            h_p = sub["min_parent_rank_idx"].apply(lambda x: x is not None and not pd.isna(x) and x < p_cap).sum()
            out[f"parent_cap_{p_cap}_recall_idx"] = round(float(h_p / n), 4)
        for v_cap in (50, 100, 150, 200, 300, 500):
            h_v = sub["true_rank_idx"].apply(lambda x: x is not None and not pd.isna(x) and x <= v_cap).sum()
            out[f"virt_cap_{v_cap}_recall_idx"] = round(float(h_v / n), 4)
        return out

    summary = {
        "n_reactions": len(vnp.ALL_REACTIONS),
        "wall_s_parallel": round(gen_wall, 1),
        "analogue_search_s": round(ana_search_s, 1),
        "slices": {
            "all_np_dev04": summarize_slice(df, "all_np_dev04"),
            "enveda_168": summarize_slice(df[df["dataset"] == "enveda_natural_products"], "enveda_168"),
            "public_np_844": summarize_slice(df[df["dataset"] == "public_natural_products"], "public_np_844"),
            "timsbench_17": summarize_slice(df[df["dataset"] == "timsbench_plant_standards"], "timsbench_17"),
        },
    }

    # MW breakdown
    mw_bins = [(0, 250, "<250"), (250, 350, "250-350"), (350, 500, "350-500"), (500, 700, "500-700"), (700, 9999, "700+")]
    summary["by_mw"] = {}
    for lo, hi, lbl in mw_bins:
        sub = df[(df["exact_mass"] >= lo) & (df["exact_mass"] < hi)]
        if len(sub):
            summary["by_mw"][lbl] = {
                "n": int(len(sub)),
                "recall_idx": round(float(sub["hit_idx"].mean()), 4),
                "recall_with_ana": round(float(sub["hit_all"].mean()), 4),
                "mean_virt_idx": round(float(sub["n_virtual_idx"].mean()), 1),
            }

    # Per-reaction analysis: total hits, unique hits (only reaction hitting that mol), total raw products
    rxn_hits = Counter()
    rxn_unique = Counter()
    rxn_env_hits = Counter()
    rxn_prods = Counter()
    for _, r in df.iterrows():
        for rn, cnt in r["rxn_prod_counts"].items():
            rxn_prods[rn] += cnt
        hr = r["hit_rxns_idx"]
        for rn in hr:
            rxn_hits[rn] += 1
            if r["dataset"] == "enveda_natural_products":
                rxn_env_hits[rn] += 1
        if len(hr) == 1:
            rxn_unique[hr[0]] += 1

    rxn_table = []
    for rxn in vnp.ALL_REACTIONS:
        rn = rxn.name
        hits = rxn_hits[rn]
        prods = rxn_prods[rn]
        rxn_table.append({
            "name": rn,
            "category": rxn.category,
            "priority": rxn.priority,
            "hits_all": hits,
            "hits_env": rxn_env_hits[rn],
            "unique_hits": rxn_unique[rn],
            "mean_raw_prods_per_mol": round(prods / len(df), 2),
            "hit_per_1k_prods": round(1000.0 * hits / max(prods, 1), 3),
        })
    rxn_table.sort(key=lambda x: (-x["hits_all"], -x["unique_hits"], x["mean_raw_prods_per_mol"]))
    summary["reactions"] = rxn_table

    # Greedy set-cover curve of reactions by marginal recall / product efficiency
    remaining = {i: set(r["hit_rxns_idx"]) for i, r in df.iterrows() if r["hit_idx"]}
    covered: set[int] = set()
    greedy = []
    avail = {r.name for r in vnp.ALL_REACTIONS}
    while avail:
        best_r = max(avail, key=lambda rn: (sum(1 for i, rs in remaining.items() if i not in covered and rn in rs), -rxn_prods[rn]))
        gain = [i for i, rs in remaining.items() if i not in covered and best_r in rs]
        if not gain:
            break
        covered.update(gain)
        avail.remove(best_r)
        greedy.append({
            "step": len(greedy) + 1,
            "reaction": best_r,
            "marginal_hits": len(gain),
            "cum_hits": len(covered),
            "cum_recall": round(len(covered) / len(df), 4),
            "mean_raw_prods": round(rxn_prods[best_r] / len(df), 2),
        })
    summary["greedy_cover"] = greedy

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\n=== STEP 1 RECALL SUMMARY ({gen_wall:.1f}s parallel) ===")
    for sl, d in summary["slices"].items():
        print(f"  {sl:16s} (n={d['n']:4d}): oracle_idx={d['oracle_F_recall_idx']:.4f} ({d['oracle_F_hits_idx']}), +ana={d['oracle_F_recall_with_ana']:.4f} ({d['oracle_F_hits_with_ana']}), "
              f"FR1={d['FR_top1_recall_idx']:.4f}, FR3={d['FR_top3_recall_idx']:.4f}, FR5={d['FR_top5_recall_idx']:.4f}, "
              f"med_virt={d['median_virtual_idx']}, mean_virt={d['mean_virtual_idx']}, 1cpu={d['mean_wall_s_1cpu']:.3f}s")
    print("\nParent cap curve (all_np_dev04):", {k: v for k, v in summary["slices"]["all_np_dev04"].items() if k.startswith("parent_cap_")})
    print("Virtual cap curve (all_np_dev04):", {k: v for k, v in summary["slices"]["all_np_dev04"].items() if k.startswith("virt_cap_")})
    print("\nBy MW:", summary["by_mw"])
    print("\nTop 35 Reactions (by hits_all):")
    for row in rxn_table[:35]:
        print(f"  {row['name']:26s} hits={row['hits_all']:3d} (env={row['hits_env']:2d}, uniq={row['unique_hits']:2d})  raw/mol={row['mean_raw_prods_per_mol']:6.1f}  eff={row['hit_per_1k_prods']:6.3f}")
    print(f"\nGreedy set cover reaches {len(covered)}/{len(df)} ({100*len(covered)/len(df):.1f}%) in {len(greedy)} reactions:")
    for g in greedy[:30]:
        print(f"  #{g['step']:2d} +{g['marginal_hits']:3d} -> {g['cum_hits']:3d} ({100*g['cum_recall']:5.2f}%)  {g['reaction']:26s} (raw/mol={g['mean_raw_prods']:.1f})")
    print(f"\nWrote {OUT_JSON} in {time.time()-t0:.1f}s total")


if __name__ == "__main__":
    main()
