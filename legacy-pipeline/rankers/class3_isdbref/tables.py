"""The candidate tables of both arms (results/rankers/class3_isdbref/PREREGISTRATION.md), through the channel's own
functions exactly as rankers/class3/table.py runs them (its worker steps: relatives_of, Generator.candidates, preorder,
base_features, the label rankers.class3.oracle.is_answer; the ranker's structure encoder in this process, torch pinned
to 4 threads), with the arm-1 relatives appended:

  arm 0   the measured analogues A and the channel's first 20 of them with a SMILES (K = 0: rankers/class3/table.py's
          _work, unchanged)
  arm 1   also the best K_ISDB ISDB structures of the molecule's ISDB list whose metric key is not among A's keys
          (isdb_relatives), with their record's SMILES, provenance rank ISDB_RANK0 + j; their (SIM, cosine, entropy,
          mass difference) appended to the analogue dict that base_features reads; their fingerprints the library's
          structure table's where it holds the key, else the record's; plus the column isdb_only (every provenance
          relative of the candidate an ISDB relative)

  --tier 2              tier 2's class-3 table (all 3,172 molecules; measured analogues search.py's, relatives' SMILES
                        from the pool's in_library rows as the registered training table, query embeddings embed.py's)
  --tier 1 --condition  tier 1's dev molecules under exact (class 3) or r0.7 (measured: the radius tool's deep list
                        post-filtered, benchmark.class3_radius.tables.filtered_lists; SMILES from build/ranker/pool_A.parquet)
                        or class1 (the cost proxy: measured analogues under the class-1 mask, ISDB unhidden)

Writes build/isdbref/cands_t{tier}_{condition}_arm{0,1}.parquet (molecule_id, smiles, mass, ik14, combos, provenance,
is_answer, FEATURES, isdb_only) and jobs_t{tier}_{condition}.parquet (per molecule: the lists' lengths, the ISDB relatives).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.class3_isdbref import BUILD, ISDB_RANK0, K_ISDB, cpus, inp  # noqa: E402

TORCH_THREADS = 4
RELATIVES, MAX_CANDIDATES, PAIRS = 20, 300, True  # rankers/class3/table.py's
FLAG = "isdb_only"

_W: dict = {}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def isdb_relatives(isdb: dict, measured_keys, k: int, smiles_of) -> list[tuple]:
    """The first `k` ISDB analogues (best first) whose key is not a measured analogue's and that have a SMILES:
    [(key, smiles, sim, cos, ent, dm)]."""
    out, seen = [], set(measured_keys)
    for key, v in isdb.items():
        if len(out) >= k:
            break
        if key in seen:
            continue
        s = smiles_of(key)
        if s:
            out.append((key, s, *map(float, v)))
    return out


def relatives(measured: dict, isdb_rels: list[tuple], smiles_of, n: int = RELATIVES) -> list:
    """The channel's relatives (relatives_of on the measured analogues) followed by the ISDB relatives at ranks
    ISDB_RANK0 + 1, + 2, ..."""
    from predict.class3.channel import relatives_of
    from predict.class3.generate import Relative
    rels = relatives_of(measured, smiles_of, n)
    rels += [Relative(k, s, ISDB_RANK0 + j + 1, sim, cos) for j, (k, s, sim, cos, _, _) in enumerate(isdb_rels)]
    return rels


def analogue_dict(measured: dict, isdb_rels: list[tuple]) -> dict:
    """The analogue dict base_features reads: the measured analogues, then the ISDB relatives' (SIM, cos, ent, dm)."""
    a = dict(measured)
    for k, _, sim, cos, ent, dm in isdb_rels:
        if k in a:
            raise ValueError(f"ISDB relative {k} is a measured analogue")
        a[k] = (sim, cos, ent, dm)
    return a


def flag_column(cands, isdb_keys: set) -> np.ndarray:
    return np.array([float(bool(isdb_keys) and all(p[1] in isdb_keys for p in c.provenance)) for c in cands], np.float64)


class Structures:
    """predict.scorers.analogue.Structures with extra (key -> packed fingerprint) rows for keys it lacks."""

    def __init__(self, base, extra: dict):
        add = [k for k in sorted(extra) if k not in base.row]
        self.row = dict(base.row)
        for i, k in enumerate(add):
            self.row[k] = len(base.fp) + i
        self.fp = np.concatenate([base.fp, np.stack([np.frombuffer(extra[k], np.uint8) for k in add])]) if add else base.fp
        self.added = len(add)


def _init(smiles_source: str, extra_fp: dict, extra_smiles: dict) -> None:
    from predict.class3.generate import Generator
    from predict.scorers.analogue import LOCAL_STRUCTURES, Structures as Base
    _W.update(gen=Generator(), structures=Structures(Base(LOCAL_STRUCTURES), extra_fp), smiles=smiles_table(smiles_source), isdb_smiles=extra_smiles)


def _work(job: tuple) -> tuple:
    """One molecule and arm: (job id, candidates' SMILES, masses, provenances, base features, isdb_only, labels, seconds)."""
    from predict.class3.channel import base_features, preorder
    from rankers.class3.oracle import is_answer
    jid, measured, isdb_rels, mass, rows, n_spectra, answer = job
    t0 = time.time()
    cands = preorder(_W["gen"].candidates(mass, relatives(measured, isdb_rels, _W["smiles"].get), PAIRS), MAX_CANDIDATES)
    X = base_features(cands, analogue_dict(measured, isdb_rels), _W["structures"], rows, n_spectra)
    flag = flag_column(cands, {r[0] for r in isdb_rels})
    lab = [is_answer(c.smiles, answer) for c in cands] if answer else [False] * len(cands)
    return jid, [c.smiles for c in cands], [c.mass for c in cands], [c.provenance for c in cands], X, flag, lab, time.time() - t0


def smiles_table(source: str) -> dict:
    """The relatives' SMILES: "in_library" (the pool's in_library rows in row order, rankers.class3.oracle.library_structures
    as the registered tier-2 table read them at 8bd97d7) or "pool_A" (build/ranker/pool_A.parquet, the served source)."""
    if source == "pool_A":
        t = pd.read_parquet(inp("build/ranker/pool_A.parquet"), columns=["molecule_key", "smiles"])
    else:
        from benchmark.class3_radius.oracle import oracle_library
        t = oracle_library()
    return dict(zip(t["molecule_key"], t["smiles"]))


def contexts_of(tier: int, ids: list, embeddings: Path, log=log) -> dict:
    """{molecule_id: predict.rerank.MoleculeContext} as rankers/class3/table.py makes them."""
    from predict.merge import load_params, molecule_query
    from predict.rerank import molecule_context
    from ranker.score import load_queries
    params = load_params()
    all_ids = list(pd.read_parquet(inp(f"build/benchmark/tier{tier}_answers.parquet"), columns=["molecule_id"])["molecule_id"].astype(str))
    rq = load_queries(inp(f"build/benchmark/tier{tier}_queries.parquet"))
    emb = np.load(embeddings)
    starts = np.r_[0, np.cumsum([len(rq[m]) for m in all_ids])].astype(int)
    if starts[-1] != len(emb):
        raise SystemExit("the query embeddings do not match the queries")
    pos = {m: i for i, m in enumerate(all_ids)}
    return {m: molecule_context(molecule_query(m, rq[m], emb[starts[pos[m]]:starts[pos[m] + 1]], params, log), rq[m]) for m in ids if m in rq}


def measured_lists(tier: int, condition: str, ids: list, smiles_of) -> tuple[dict, pd.DataFrame | None]:
    """{molecule_id: measured analogues (<= 100)} of a tier and condition."""
    from rankers.class3_isdbref.search import read_lists
    if tier == 2:
        return read_lists(BUILD / "analogues_t2_class3.parquet"), None
    if condition == "class1":
        return read_lists(BUILD / "analogues_t1_class1.parquet"), None
    from benchmark.class3_radius import BUILD as RB
    from benchmark.class3_radius.core import BY_NAME
    from benchmark.class3_radius.dump import deep_lists
    from benchmark.class3_radius.structures import Library as Structs, answers_t1
    from benchmark.class3_radius.tables import filtered_lists
    ans = answers_t1()
    ans = ans[ans["molecule_id"].isin(set(ids))].reset_index(drop=True)
    depth = int(json.loads((RB / "dump.json").read_text())["depth"])
    fl = filtered_lists(deep_lists(), ans, Structs(), [BY_NAME[condition]], depth, smiles_of)
    return dict(zip(fl["molecule_id"], fl["analogues"])), fl.drop(columns=["analogues"])


def build(tier: int, condition: str, processes: int) -> dict:
    import torch
    from predict.class3.channel import FEATURES, StructureEmbedder, combo_label, ranker_columns
    from predict.class3.generate import inchikey14
    from ranker.model import PairModel
    from benchmark.baselines import raw_query_rows
    from rankers.class3_isdbref.embed import CHECKPOINT
    from rankers.class3_isdbref.references import Refs
    from rankers.class3_isdbref.search import read_lists
    t0 = time.time()
    if tier == 2:
        ans = pd.read_parquet(inp("build/benchmark/tier2_answers.parquet"), columns=["molecule_id", "smiles"])
        ans["molecule_id"] = ans["molecule_id"].astype(str)
        source, embeddings, isdb_file = "in_library", BUILD / "query_embeddings_t2.npy", BUILD / "isdb_t2_class3.parquet"
    else:
        from benchmark.class3_radius.structures import answers_t1
        ans = answers_t1()[["molecule_id", "smiles"]]
        source, embeddings = "pool_A", inp("build/merge/query_embeddings_t1.npy")
        isdb_file = BUILD / f"isdb_t1_{'class3' if condition == 'exact' else condition}.parquet"
    ids = list(ans["molecule_id"])
    smiles = smiles_table(source)
    measured, meta = measured_lists(tier, condition, ids, smiles.get)
    refs = Refs()
    isdb = read_lists(isdb_file)
    rels = {m: isdb_relatives(isdb.get(m, {}), measured.get(m, {}).keys(), K_ISDB, refs.key_smiles.get) for m in ids}
    need = sorted({r[0] for v in rels.values() for r in v})
    extra_fp = {k: refs.fp[refs.key_row[k]].tobytes() for k in need}
    log(f"tier {tier} {condition}: {len(ids):,} molecules, {sum(bool(v) for v in rels.values()):,} with ISDB relatives ({len(need):,} distinct)")
    torch.set_num_threads(TORCH_THREADS)
    model = PairModel.load(inp(CHECKPOINT), "cpu")[0]
    contexts = contexts_of(tier, ids, embeddings)
    rows_of = raw_query_rows(tier)
    answer_of = dict(zip(ans["molecule_id"], ans["smiles"]))
    empty = pd.DataFrame()
    jobs = []
    for m in ids:
        if m not in contexts:
            continue
        base = (measured.get(m, {}), contexts[m].query.mass, rows_of.get(m, empty), contexts[m].n_spectra, answer_of.get(m))
        jobs.append(((m, 0), base[0], [], *base[1:]))
        if rels[m]:
            jobs.append(((m, 1), base[0], rels[m], *base[1:]))
    embedder = StructureEmbedder(model)
    parts = {0: [], 1: []}
    work_s = rank_s = 0.0
    with get_context("spawn").Pool(processes, initializer=_init, initargs=(source, extra_fp, {})) as pool:
        for i, (jid, smi, masses, provs, X, flag, lab, w_s) in enumerate(pool.imap(_work, jobs, chunksize=2)):
            m, arm = jid
            t1 = time.time()
            e, ok = embedder.embed(smi) if smi else (np.zeros((0, 1)), np.zeros(0, bool))
            X = ranker_columns(X, e, ok, contexts[m].query)
            rank_s += time.time() - t1
            work_s += w_s
            if smi:
                df = pd.DataFrame(X, columns=list(FEATURES))
                df[FLAG] = flag
                df.insert(0, "molecule_id", m)
                df.insert(1, "smiles", smi)
                df.insert(2, "mass", masses)
                df.insert(3, "combos", [json.dumps(sorted({combo_label(p[2]) for p in pv})) for pv in provs])
                df.insert(4, "provenance", [json.dumps(pv) for pv in provs])
                df.insert(5, "is_answer", lab)
                parts[arm].append(df)
            if (i + 1) % 1000 == 0:
                log(f"{i + 1:,} of {len(jobs):,} jobs; worker {work_s:.0f} s, ranker {rank_s:.0f} s")
    arm1_same = [m for m in ids if m in contexts and not rels[m]]
    out = {}
    stem = f"t{tier}_{condition}"
    ik_cache: dict = {}
    for arm in (0, 1):
        t = pd.concat(parts[arm], ignore_index=True) if parts[arm] else pd.DataFrame(columns=["molecule_id", "smiles"])
        if arm == 1:  # molecules without ISDB relatives: arm 1's rows are arm 0's
            a0 = out[0]
            t = pd.concat([t, a0[a0["molecule_id"].isin(set(arm1_same))]], ignore_index=True)
            order = {m: i for i, m in enumerate(ids)}  # arm 0's molecule order (the answers'), each molecule's rows in SMILES order
            t = t.iloc[np.argsort(t["molecule_id"].map(order).to_numpy(), kind="stable")].reset_index(drop=True)
        else:
            t.insert(3, "ik14", [ik_cache.setdefault(s, inchikey14(s)) for s in t["smiles"]])
        if arm == 1:
            t["ik14"] = [ik_cache.setdefault(s, inchikey14(s)) for s in t["smiles"]]
            t = t[list(out[0].columns)]
        t.to_parquet(BUILD / f"cands_{stem}_arm{arm}.parquet", index=False)
        out[arm] = t
    lib_rows = pd.read_parquet(inp("build/rankers/analogue/kaggle_dataset/analogue_structures.parquet"), columns=["molecule_key"])
    libk = set(lib_rows["molecule_key"])
    jm = pd.DataFrame({"molecule_id": ids, "n_measured": [len(measured.get(m, {})) for m in ids], "n_isdb_list": [len(isdb.get(m, {})) for m in ids],
                       "n_isdb_relatives": [len(rels[m]) for m in ids], "isdb_relatives": [json.dumps([r[0] for r in rels[m]]) for m in ids],
                       "isdb_relatives_in_library": [sum(r[0] in libk for r in rels[m]) for m in ids],
                       "isdb_best_sim": [rels[m][0][2] if rels[m] else np.nan for m in ids]})
    if meta is not None:
        jm = jm.merge(meta[["molecule_id", "n_deep", "hidden_in_deep", "n_analogues", "n_relatives", "truncated_20", "truncated_100"]], on="molecule_id", how="left")
    jm.to_parquet(BUILD / f"jobs_{stem}.parquet", index=False)
    rec = {"tier": tier, "condition": condition, "molecules": len(ids), "relatives_smiles": source, "embeddings": str(embeddings),
           "settings": {"relatives": RELATIVES, "k_isdb": K_ISDB, "isdb_rank0": ISDB_RANK0, "max_candidates": MAX_CANDIDATES, "pairs": PAIRS,
                        "processes": processes, "torch_threads": TORCH_THREADS},
           "isdb": {"molecules_with_isdb_relatives": int((jm["n_isdb_relatives"] > 0).sum()), "relatives_median_when_any": float(jm.loc[jm["n_isdb_relatives"] > 0, "n_isdb_relatives"].median()) if (jm["n_isdb_relatives"] > 0).any() else 0,
                    "distinct_isdb_relatives": len(need), "of_which_library_structures": int(sum(k in libk for k in need)),
                    "isdb_lists_at_depth_short_of_k": int(((jm["n_isdb_list"] >= 200) & (jm["n_isdb_relatives"] < K_ISDB)).sum())},
           "seconds": {"worker": round(work_s, 1), "ranker": round(rank_s, 1), "wall": round(time.time() - t0, 1)}}
    for arm in (0, 1):
        t = out[arm]
        rec[f"arm{arm}"] = {"rows": len(t), "molecules_with_candidates": int(t["molecule_id"].nunique()),
                            "molecules_with_answer": int(t.loc[t["is_answer"].astype(bool), "molecule_id"].nunique()) if tier == 2 else None,
                            "answer_rows": int(t["is_answer"].sum()) if tier == 2 else None, "isdb_only_rows": int(t[FLAG].sum())}
    (BUILD / f"cands_{stem}.json").write_text(json.dumps(rec, indent=1) + "\n")
    log(f"tables {stem}: {json.dumps(rec)}")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, required=True)
    ap.add_argument("--condition", default="class3", choices=["class3", "exact", "r0.7", "class1"])
    ap.add_argument("--processes", type=int, default=cpus())
    a = ap.parse_args()
    build(a.tier, "class3" if a.tier == 2 else a.condition, a.processes)


if __name__ == "__main__":
    main()
