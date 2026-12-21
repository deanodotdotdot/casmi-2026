"""Independent leak audit of the Track Y4 pools (RDKit; shares no filtering code with `run.py` or the generator).

For every emitted pool of every config (5 conditions x 1,175 molecules) it re-derives, from the saved rows, the saved
condition inputs and the formula index:
  1. every generating seed is one of the condition's saved seeds of rank <= K at a blind formula, is a surviving known
     row of the condition, and is not a protected (final_slice_t1) key;
  2. Class 3: no generating seed or parent is an answer key; for B_tier3b every generating seed and parent has
     Morgan-2048 Tanimoto < 0.72 to the answer (recomputed here with RDKit from the SMILES);
  3. every emitted key equals the competition key recomputed from its SMILES, its RDKit formula equals its formula
     key (for a charged structure: hydrogens minus the net formal charge, the pipeline's neutral convention), and the
     formula is one of the condition's blind formulas;
  4. no emitted key is a protected key, a surviving known row, or a formula-index key that the condition did not delete
     (A: any index key; B_tier3a: any index key but the answer; B_tier3b: any index key with T < 0.72 to the answer);
  5. no answer in a Cond A pool; no duplicate key and contiguous ranks in every pool;
  6. the plug-in parquet has no forbidden column and every row loads through `PluginCandidate.from_mapping` (the
     vendored Big 1C schema) with the same set of score fields.

  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16b_y4_seed_edit_gen/verify.py
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
import sys
import time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.paths import INPUTS, OUT  # noqa: E402

HERE = Path(__file__).resolve().parent
WORK = OUT / "w16b_y4_seed_edit_gen"
TAU = 0.72
K_OF = {"C_K10": 10, "C_K25": 25, "D_Blocal25_or_C10": 10, "D_fast_c4top3_cap100": 10, "D_lite_noC4_cap100": 10}
PARENTS = Path("/home/dean/mass-spec-6-0a5a15-w16b-y3-precomp-bench/build/w16b_y3_precomp_bench/parent_pool/parents.parquet")
_G: dict = {}


def log(s):
    print(time.strftime("%H:%M:%S"), s, flush=True)


def _fp(smi):
    from pipeline.evaluation.boardsim_ac_data import morgan2048_fp
    c = _G.setdefault("fp", {})
    if smi not in c:
        c[smi] = morgan2048_fp(smi)
    return c[smi]


def _tan(a, b):
    from rdkit import DataStructs
    fa, fb = _fp(a), _fp(b)
    if fa is None or fb is None:
        return float("nan")
    return float(DataStructs.TanimotoSimilarity(fa, fb))


def _fk(smi):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from pipeline.formula import rules as R
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    import re
    from rdkit.Chem import GetFormalCharge
    f = CalcMolFormula(m)
    q = GetFormalCharge(m)
    v = R.parse_formula(re.sub(r"[+-]\d*$", "", f))
    if v is None:
        return f"unparsed:{f}"
    # the pipeline's neutral convention for a charged structure: hydrogens minus the net formal charge
    v = np.asarray(v, np.int64).copy()
    v[1] -= q
    if v[1] < 0:
        return f"unparsed:{f}"
    return int(R.pack_keys(v[None, :])[0])


def _index(fk):
    c = _G.setdefault("idx", {})
    if fk not in c:
        from pipeline.formula_to_isomer.lookup import Index
        if "I" not in _G:
            _G["I"] = Index(INPUTS / "formula_to_isomer/index")
        e = _G["I"].entries(int(fk))
        c[fk] = dict(zip(e["key"].to_pylist(), e["smiles"].to_pylist()))
    return c[fk]


def check_molecule(task):
    from rdkit import RDLogger
    from pipeline.formula_to_isomer import structures
    RDLogger.DisableLog("rdApp.*")
    Q, pools, protected, parent_smiles = task
    truth = set(Q["eval"]["truth_keys"])
    ans = Q["eval"]["primary_smiles"]
    v: dict[str, int] = {}
    n = {"pools": 0, "rows": 0, "seed_checks": 0, "parent_checks": 0}
    max_t = {"seed_B_tier3b": 0.0, "parent_B_tier3b": 0.0}
    ckey: dict[str, str | None] = {}   # per molecule: the same product recurs across its 15 pools
    fkey: dict[str, object] = {}

    def bad(k, msg=None):
        v[k] = v.get(k, 0) + 1
        if msg and len(_G.setdefault("examples", [])) < 20:
            _G["examples"].append(msg)

    for (cond, cfg), rows in pools.items():
        G = Q["gen"][cond]
        n["pools"] += 1
        fks = {int(fk) for fk, _ in G["formulas"]}
        seeds = {str(k): (int(r), str(s), int(fk)) for r, k, s, fk in G["seeds"]}
        allowed_seeds = {k for k, (r, s, fk) in seeds.items() if r <= K_OF[cfg] and fk in fks}
        df_keys = set(G["df_keys"])
        keys = [r["key"] for r in rows]
        if len(set(keys)) != len(keys):
            bad("duplicate_key")
        if [r["gen_rank"] for r in rows] != list(range(1, len(rows) + 1)):
            bad("rank_gap")
        if cond.startswith("A_") and truth & set(keys):
            bad("answer_in_cond_a_pool", f"{Q['molecule_id']} {cond} {cfg}")
        for r in rows:
            n["rows"] += 1
            sk = [x for x in str(r["seed_keys"]).split(",") if x]
            if not sk:
                bad("row_without_seed")
            for s in sk:
                if s.startswith("parent:"):
                    p = s[len("parent:"):]
                    n["parent_checks"] += 1
                    if p in truth:
                        bad("parent_is_answer", f"{Q['molecule_id']} {cond} {p}")
                    if p in protected:
                        bad("parent_protected")
                    if cond == "B_tier3b":
                        t = _tan(parent_smiles[p], ans)
                        max_t["parent_B_tier3b"] = max(max_t["parent_B_tier3b"], t)
                        if not t < TAU:
                            bad("parent_tier3b_congener", f"{Q['molecule_id']} {p} T={t:.3f}")
                    continue
                n["seed_checks"] += 1
                if s not in allowed_seeds:
                    bad("seed_not_an_allowed_seed", f"{Q['molecule_id']} {cond} {cfg} {s}")
                if s not in df_keys:
                    bad("seed_not_a_surviving_known_row")
                if s in protected:
                    bad("seed_protected")
                if cond.startswith("B_") and s in truth:
                    bad("seed_is_answer", f"{Q['molecule_id']} {cond} {s}")
                if cond == "B_tier3b":
                    t = _tan(seeds[s][1], ans)
                    max_t["seed_B_tier3b"] = max(max_t["seed_B_tier3b"], t)
                    if not t < TAU:
                        bad("seed_tier3b_congener", f"{Q['molecule_id']} {s} T={t:.3f}")
            if r["smiles"] not in ckey:
                ckey[r["smiles"]] = structures.competition_key(r["smiles"])
            k = ckey[r["smiles"]]
            if k != r["key"]:
                bad("key_mismatch", f"{r['smiles']} {k} != {r['key']}")
            if r["smiles"] not in fkey:
                fkey[r["smiles"]] = _fk(r["smiles"])
            fk = fkey[r["smiles"]]
            if "+" in r["smiles"] or "-]" in r["smiles"]:
                n["charged_rows"] = n.get("charged_rows", 0) + 1
            if isinstance(fk, str):
                bad("formula_unparsed_by_rdkit_string", f"{r['smiles']} {fk}")
            elif fk != int(r["formula_key"]):
                bad("formula_mismatch", f"{r['smiles']} {fk} != {r['formula_key']}")
            if int(r["formula_key"]) not in fks:
                bad("formula_not_blind")
            if r["key"] in protected:
                bad("output_protected")
            if r["key"] in df_keys:
                bad("output_is_surviving_known_row")
            idx = _index(int(r["formula_key"]))
            if r["key"] in idx:
                if cond.startswith("A_"):
                    bad("output_is_index_key_cond_a")
                elif cond == "B_tier3a" and r["key"] not in truth:
                    bad("output_is_undeleted_index_key_3a", f"{Q['molecule_id']} {r['key']}")
                elif cond == "B_tier3b" and r["key"] not in truth and not _tan(idx[r["key"]], ans) >= TAU:
                    bad("output_is_undeleted_index_key_3b", f"{Q['molecule_id']} {r['key']}")
    return Q["molecule_id"], v, n, max_t, _G.get("examples", [])[:5]


def main():
    t0 = time.time()
    sys.path.insert(0, str(HERE))
    import run as RUN
    from pipeline.seed_edit_gen import placer_schema as S
    from pipeline.seed_edit_gen import plugin as PL
    prep = RUN.load_prep()
    with gzip.open(WORK / "emit.json.gz", "rt") as fh:
        emit = json.load(fh)
    protected = set(prep["protected_keys"])
    pk = pd.read_parquet(PARENTS, columns=["key", "smiles"])
    by: dict[str, dict] = {}
    need_parents: dict[str, set] = {}
    for e in emit:
        by.setdefault(e["molecule_id"], {})[(e["condition"], e["config"])] = e["rows"]
        for r in e["rows"]:
            for s in str(r["seed_keys"]).split(","):
                if s.startswith("parent:"):
                    need_parents.setdefault(e["molecule_id"], set()).add(s[len("parent:"):])
    psmi = dict(zip(pk.key.astype(str), pk.smiles.astype(str)))
    tasks = [(prep["queries"][m], by[m], protected, {p: psmi[p] for p in need_parents.get(m, ())})
             for m in sorted(by)]
    viol: dict[str, int] = {}
    tot = {"pools": 0, "rows": 0, "seed_checks": 0, "parent_checks": 0, "charged_rows": 0}
    max_t = {"seed_B_tier3b": 0.0, "parent_B_tier3b": 0.0}
    examples = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i, (mid, v, n, mt, exs) in enumerate(ex.map(check_molecule, tasks, chunksize=4)):
            for k, x in v.items():
                viol[k] = viol.get(k, 0) + x
            for k in tot:
                tot[k] += n.get(k, 0)
            for k in max_t:
                max_t[k] = max(max_t[k], mt[k])
            examples += exs
            if (i + 1) % 200 == 0:
                log(f"verified {i + 1}/{len(tasks)}")
    # 6. plug-in parquet
    p = WORK / "seed_edit_pools_dev23.parquet"
    df = pd.read_parquet(p)
    forb = sorted((set(df.columns) & PL.FORBIDDEN_COLUMNS) | ((set(df.columns) - set(PL.BOOKKEEPING)) & S.FORBIDDEN_INPUTS))
    score_sets = set()
    n_loaded = 0
    for r in df.to_dict("records"):
        c = S.PluginCandidate.from_mapping(PL.plugin_row(r))
        score_sets.add(tuple(sorted(c.scores)))
        n_loaded += 1
    sealed = 0
    from pipeline.evaluation import boardsim_ac_data as BAD
    sealed = int(sum(BAD.cluster_is_sealed(Q["eval"]["cluster_id"]) for Q in prep["queries"].values()))
    res = {"checked": tot, "violations": viol, "n_violations": int(sum(viol.values())), "examples": examples[:20],
           "max_tanimoto_to_answer": {k: round(v, 4) for k, v in max_t.items()},
           "plugin_parquet": {"rows": int(len(df)), "forbidden_columns": forb, "loaded_rows": n_loaded,
                              "score_field_sets": [list(s) for s in score_sets]},
           "sealed_clusters_in_cohort": sealed, "protected_keys": len(protected),
           "molecules": len(tasks), "seconds": round(time.time() - t0, 1)}
    RUN.dump(HERE / "leak_audit.json", res)
    log(json.dumps({k: res[k] for k in ("checked", "violations", "max_tanimoto_to_answer", "plugin_parquet")}))


if __name__ == "__main__":
    main()
