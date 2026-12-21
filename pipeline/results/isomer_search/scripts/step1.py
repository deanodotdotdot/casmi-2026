"""Step 1 of the enumerate-and-score experiment (pipeline/docs/enumerate-and-score.md, section 11): correctness and
runtime on up to 24 identities of Public natural products in folds 0 and 1, before any label is read.

  /home/dean/mass-spec/.venv/bin/python -I pipeline/results/isomer_search/scripts/step1.py run --record pipeline/results/isomer_search/step1.json \
      [--out build/isomer_search/step1] [--n 24] [--processes 32] [--reuse]
  taskset -c 0-15 /home/dean/mass-spec/.venv/bin/python -I pipeline/results/isomer_search/scripts/step1.py profile \
      --record pipeline/results/isomer_search/step1.json --processes 16 [--depths 3 2 1]

`run` checks correctness and coverage at the recipe's setting; `profile` measures the runtime of every registered
setting in one session and takes the decision. Outputs go to build/isomer_search/ of the checkout that holds this
script; the shared inputs are read from the main checkout's build/.

The panel: the deduplicated combined population's identity groups whose primary dataset is Public natural products,
in molecule folds 0 and 1, ordered by the SHA-256 of the canonical JSON array [20261114, component_id] (UTF-8), the
first --n; each group's primary case. No outcome chooses it.

What it runs, for that panel, on the main checkout's index, reference spectra, ranker and GLACIER (real paths):
  ordinary   the pipeline's chain (spectra, formula, formula_rank, formula_to_isomer) from the panel's three-spectrum
             queries; the baseline ranking (ranker-glacier, the reference file with the query's twins hidden); the
             isomer search at the first recipe (ledger with hashes); the ranking adapter (research: every admitted
             candidate simulated)
  hidden     the answer-hidden view (pipeline/evaluation/hidden_view.py: it asserts that no hidden key is left among a
             molecule's candidates); the baseline ranking on it (every reference spectrum of the identity group hidden);
             the search (ledger with SMILES); the adapter
  profile    the ordinary condition's search and adapter again at each registered setting (depth 3, 2 and 1), in
             production's form, one worker per physical core: the timings the decision is taken from
What it reads, and nothing else: the invariants (ranking parity with expansion disabled: the adapter admitting nothing
equals the ranking stage; the known rows of the treatment against the baseline's; complete enumeration of sampled
states against an independent enumeration; every search finished), the coverage statuses, and the runtime (seconds per
query, neighbours per state, identity conversions per query, ledger bytes per row). No place of an answer, no recall.

The runtime target (section 11): at most two additional hours for a 400-query file on Kaggle's four CPUs. The
projection: the mean core-seconds per query on this box (the CPU time of each query's search worker, one core, and of
MIST's inference in the main process: process CPU time, so other jobs on the box do not inflate it) times 400, times Kaggle's measured slowdown against four CPUs of this box for the ranking stage
(1,279 s against 410.6 s: pipeline/deploy/README.md), over 4 CPUs; plus GLACIER's extra simulations at the archive's
Kaggle rate (132 ms each, the slower end of 108 to 132 ms: pipeline/deploy/README.md), with production simulating only
the qualified admitted candidates (and the worst case, 20 per query, reported beside it); plus the ranker's cosines of
the proposals, measured as the slowdown's own baseline was: the adapter on four CPUs of this box with Kaggle's worker
setting (4 torch threads, 4 fingerprint processes), times 400 / the queries, times the same slowdown. The first setting
in the registered order (depth 3, then depth 2 at width 2, then depth 1) whose projection meets the target is chosen;
none meeting it is a cost failure.

Review note, 15 November 2026: until then `profile` ran the adapter on 16 torch threads and 16 fingerprint processes and
multiplied that wall time by the four-CPU slowdown, which understated the proposals' cosines. `profile --reuse-searches`
measures the adapters again on four CPUs and reads the profile's searches when their records name this machine session.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

# Paths (a branch's own logic until it is folded into main's pipeline/paths.py): the shared built inputs are read,
# read-only, from the main checkout's build/; what this script writes, and MIST's installed copy, are in the build/ of
# the checkout that holds this code (the repository's rule since 15 November 2026).
MAIN = Path("/home/dean/mass-spec")
ROOT = Path(__file__).resolve().parents[4]
OWN = ROOT / "build" / "isomer_search"
EVALUATION = MAIN / "build" / "evaluation"
INDEX = MAIN / "build" / "formula_to_isomer" / "index"
REFERENCE = MAIN / "build" / "isomer_rank" / "reference"
LIBRARY = MAIN / "build" / "clean" / "combined.parquet"
RANKER = MAIN / "build" / "isomer_rank" / "ranker" / "sim67.pt"
GLACIER = MAIN / "build" / "glacier" / "glacier_msg.ckpt"
STORES = [MAIN / "build" / "glacier" / "cache" / "MH_35eV", MAIN / "build" / "glacier" / "simulations" / "MH_35eV",
          MAIN / "build" / "simulated_feature" / "simulations" / "MH_35eV", MAIN / "build" / "glacier" / "isomers" / "simulations" / "MH_35eV"]
MIST = OWN / "mist" / "mist_msg_aug.ckpt"  # pipeline/mist/__init__.py install --to build/isomer_search/mist
DATASET = "public_natural_products"
SEED = 20261114
FOLDS = (0, 1)
KAGGLE_SLOWDOWN = 1279.0 / 410.6  # the ranking stage on Kaggle's 4 CPUs against 4 CPUs of this box (pipeline/deploy/README.md)
KAGGLE_GLACIER_S = 0.132  # seconds per GLACIER simulation on Kaggle's 4 CPUs, the slower end of the archive's 108 to 132 ms
KAGGLE_CPUS = 4  # also the adapter's torch threads and fingerprint processes in `profile`, on that many CPUs of this box
TARGET_S = 2 * 3600.0
QUERIES = 400
FALLBACK = ((3, 2), (2, 2), (1, 2))  # (depth, width) in the registered order (section 11)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def panel(n: int) -> list[dict]:
    from pipeline.evaluation import catalog
    c = catalog.combined(EVALUATION)
    c = c[(c.primary_dataset == DATASET) & c.fold.astype(str).isin([str(f) for f in FOLDS])].copy()  # fold is text ("external_check" beside the digits)
    c["order"] = [hashlib.sha256(json.dumps([SEED, g], separators=(",", ":")).encode()).hexdigest() for g in c.component_id]
    c = c.sort_values("order").head(n)
    return [{"component_id": r.component_id, "case_id": r.primary_case_id, "fold": int(r.fold), "hash": r.order} for r in c.itertuples()]


def twins_hide(cases, out_file) -> dict:
    """The ranking stage's hide file of the ordinary condition: the query's own library twins (the evaluation runner's
    `twins` file)."""
    from pipeline.evaluation import catalog
    d = Path(catalog.entry(DATASET, EVALUATION)["dir"])
    lib = pq.read_table(LIBRARY, columns=["observation_key"]).to_pandas().reset_index().rename(columns={"index": "library_row"})
    tw = pq.read_table(d / "manifests" / "acquisition_twins.parquet", columns=["case_id", "library_row"]).to_pandas().drop_duplicates()
    tw = tw[tw.case_id.isin(set(cases))].merge(lib, on="library_row", how="left", validate="many_to_one").dropna().drop_duplicates(["case_id", "observation_key"])
    pq.write_table(pa.table({"molecule_id": tw.case_id.to_numpy(str), "observation_key": tw.observation_key.to_numpy(str)}), out_file)
    return {"rows": int(len(tw)), "cases": int(tw.case_id.nunique())}


def ranking_kwargs(cache: Path) -> dict:
    return {"ranker": RANKER, "glacier": GLACIER, "simulations": [d for d in STORES if d.is_dir()], "simulation_cache": cache}


# ------------------------------------------------------------------------------------------------------- invariants

V4 = ["molecule_id", "rank", "key", "smiles", "formula_key", "formula_rank", "score", "prior", "formula", "spectral", "fragment", "analogue",
      "library_cosine", "library_spectra", "promoted", "source", "simulated"]


def parity(baseline: Path, adapter: Path) -> dict:
    """The adapter's ranked.parquet in ranked/v4's columns against the ranking stage's: equal, row for row."""
    a = pq.read_table(baseline / "ranked.parquet").select(V4)
    b = pq.read_table(adapter / "ranked.parquet").select(V4)
    same = a.equals(b)
    ma = pq.read_table(baseline / "molecules.parquet").to_pandas()
    mb = pq.read_table(adapter / "molecules.parquet").to_pandas()[ma.columns]
    return {"ranked_rows": a.num_rows, "ranked_equal": bool(same), "molecules_equal": bool(ma.equals(mb))}


def known_rows(baseline: Path, treatment: Path) -> dict:
    """Per molecule: with no admitted candidate, the treatment's rows equal the baseline's; with one, the known rows
    keep their order and features and move by one offset."""
    a = pq.read_table(baseline / "ranked.parquet").to_pandas()
    b = pq.read_table(treatment / "ranked.parquet").to_pandas()
    mb = pq.read_table(treatment / "molecules.parquet").to_pandas().set_index("molecule_id")
    out = {"molecules": 0, "without_admitted_equal": 0, "without_admitted": 0, "with_admitted": 0, "with_admitted_order_kept": 0,
           "with_admitted_features_kept": 0, "with_admitted_one_offset": 0}
    for m, ga in a.groupby("molecule_id", sort=True):
        gb = b[b.molecule_id == m]
        out["molecules"] += 1
        if mb.loc[m, "n_admitted"] == 0:
            out["without_admitted"] += 1
            out["without_admitted_equal"] += int(ga[V4].reset_index(drop=True).equals(gb[V4].reset_index(drop=True)))
            continue
        out["with_admitted"] += 1
        kb = gb[gb.source == "index"].reset_index(drop=True)
        ka = ga.head(len(kb)).reset_index(drop=True)
        out["with_admitted_order_kept"] += int(ka.key.tolist() == kb.key.tolist())
        feats = ["formula", "spectral", "simulated", "library_cosine", "promoted", "formula_rank"]
        out["with_admitted_features_kept"] += int(ka[feats].equals(kb[feats]))
        d = (kb.score - ka.score).to_numpy()
        off = mb.loc[m, "known_offset"]
        out["with_admitted_one_offset"] += int(len(d) == 0 or np.allclose(d, off, rtol=0, atol=1e-9))
    return out


def independent_neighbours(smiles: str) -> set:
    """The valid one-edit products of a search identity by an implementation written apart from edits.State (the probe's
    plain approach: every raw edit rebuilt from scratch from the Kekule matrix), for the completeness check."""
    from rdkit import Chem
    m = Chem.MolFromSmiles(smiles)
    Chem.RemoveStereochemistry(m)
    Chem.Kekulize(m, clearAromaticFlags=True)
    n = m.GetNumAtoms()
    z = [a.GetAtomicNum() for a in m.GetAtoms()]
    h = [a.GetTotalNumHs() for a in m.GetAtoms()]
    b = np.zeros((n, n), int)
    for x in m.GetBonds():
        i, j = x.GetBeginAtomIdx(), x.GetEndAtomIdx()
        b[i, j] = b[j, i] = int(x.GetBondTypeAsDouble())
    order = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    hsum = sum(h)

    def build(c, g):
        if (c < 0).any() or (c > 3).any() or min(g) < 0:
            return None
        rw = Chem.RWMol()
        for zi, hi in zip(z, g):
            a = Chem.Atom(zi)
            a.SetNumExplicitHs(int(hi))
            a.SetNoImplicit(True)
            rw.AddAtom(a)
        for i in range(n):
            for j in range(i + 1, n):
                if c[i, j]:
                    rw.AddBond(i, j, order[int(c[i, j])])
        x = rw.GetMol()
        if len(Chem.GetMolFrags(x)) != 1:
            return None
        x.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(x)
        x = Chem.MolFromSmiles(Chem.MolToSmiles(x, kekuleSmiles=True))  # the edited graph's canonical Kekule SMILES, parsed
        if x is None or any(a.GetNumRadicalElectrons() or a.GetFormalCharge() for a in x.GetAtoms()):
            return None
        if sum(a.GetTotalNumHs() for a in x.GetAtoms()) != hsum:
            return None
        s = Chem.MolToSmiles(x)
        y = Chem.MolFromSmiles(s)
        return s if y is not None and Chem.MolToSmiles(y) == s else None

    out = set()
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if b[i, j]]
    for x in range(len(edges)):
        u, v = edges[x]
        for y in range(x + 1, len(edges)):
            w, zz = edges[y]
            if len({u, v, w, zz}) < 4:
                continue
            for p, q in (((u, w), (v, zz)), ((u, zz), (v, w))):
                c = b.copy()
                for i, j, d in ((u, v, -1), (w, zz, -1), (*p, 1), (*q, 1)):
                    c[i, j] += d
                    c[j, i] += d
                s = build(c, h)
                if s:
                    out.add(s)
    for u in range(n):
        if not h[u]:
            continue
        for e in edges:
            for v, w in (e, e[::-1]):
                if u in (v, w):
                    continue
                c = b.copy()
                g = list(h)
                c[v, w] -= 1
                c[w, v] -= 1
                c[u, v] += 1
                c[v, u] += 1
                g[u] -= 1
                g[w] += 1
                s = build(c, g)
                if s:
                    out.add(s)
    out.discard(smiles)
    return out


def completeness(search: Path, n_states: int = 12) -> dict:
    """edits.State.neighbours against independent_neighbours on the first seeds of the first searched molecules."""
    from pipeline.isomer_search import edits as E
    mols = pq.read_table(search / "molecules.parquet").to_pylist()
    states = []
    for m in mols:
        for f in json.loads(m["formulas"]):
            for s in f.get("seeds", [])[:1]:
                states.append(s["smiles"])
        if len(states) >= n_states:
            break
    res = []
    for s in states[:n_states]:
        mine = {p.smiles for p in E.State(s).neighbours()[0]}
        theirs = independent_neighbours(s)
        res.append({"state": s, "neighbours": len(mine), "independent": len(theirs), "equal": mine == theirs})
    return {"states": res, "all_equal": all(r["equal"] for r in res)}


# ---------------------------------------------------------------------------------------------------------- runtime

def runtime(search: Path, adapter: Path | None) -> dict:
    from pipeline.formula_rank.stage import quantiles
    m = pq.read_table(search / "molecules.parquet").to_pandas()
    rec = json.loads((search / "record.json").read_text())
    searched = m[m.n_formulas_searched > 0]
    per_state = (searched.distinct_products / searched.neighbourhoods_enumerated.clip(lower=1))
    out = {"molecules": len(m), "searched": len(searched), "status": m.status.value_counts().to_dict(),
           "seconds_search_per_query": quantiles(m.seconds_search), "seconds_mist_per_query": quantiles(m.seconds_mist),
           "seconds_seeds_per_query": quantiles(m.seconds_seeds), "seconds_enumerate_per_query": quantiles(m.seconds_enumerate),
           "seconds_convert_per_query": quantiles(m.seconds_convert), "seconds_search_mean": float(m.seconds_search.mean()),
           "seconds_mist_mean": float(m.seconds_mist.mean()), "seconds_search_p95": float(np.percentile(m.seconds_search, 95)),
           "cpu_seconds_search_per_query": quantiles(m.cpu_seconds_search), "cpu_seconds_mist_per_query": quantiles(m.cpu_seconds_mist),
           "cpu_seconds_search_mean": float(m.cpu_seconds_search.mean()), "cpu_seconds_mist_mean": float(m.cpu_seconds_mist.mean()),
           "cpu_seconds_search_p95": float(np.percentile(m.cpu_seconds_search, 95)), "cpu_seconds_search_max": float(m.cpu_seconds_search.max()),
           "expanded_states_per_query": quantiles(m.expanded_states), "neighbourhoods_enumerated_per_query": quantiles(m.neighbourhoods_enumerated),
           "neighbours_per_state": quantiles(per_state) if len(searched) else None, "scored_rows_per_query": quantiles(m.scored_rows),
           "n_scored_per_query": quantiles(m.n_scored), "identity_conversions_per_query": quantiles(m.identity_conversions),
           "identity_failures": int(m.identity_failures.sum()), "seconds_per_identity_conversion": float(m.seconds_convert.sum() / max(1, m.identity_conversions.sum())),
           "ledger": rec["counts"].get("ledger"), "torch_threads": rec["numerics"]["torch_threads"], "processes": rec["numerics"]["processes"]}
    box_core = out["cpu_seconds_search_mean"] + out["cpu_seconds_mist_mean"]  # process CPU time: core-seconds, whatever else the box ran
    proj = {"box_core_seconds_per_query": round(box_core, 2), "kaggle_search_s": round(box_core * QUERIES * KAGGLE_SLOWDOWN / KAGGLE_CPUS, 1)}
    if adapter is not None:
        ar = json.loads((adapter / "record.json").read_text())
        g = pq.read_table(adapter / "generated.parquet").to_pandas()
        n_mol = ar["counts"]["molecules"]
        qualified = int(g.qualified.sum())
        proj["qualified_per_query"] = round(qualified / n_mol, 2)
        proj["kaggle_glacier_s"] = round(qualified / n_mol * QUERIES * KAGGLE_GLACIER_S, 1)
        proj["kaggle_glacier_worst_s"] = round(20 * QUERIES * KAGGLE_GLACIER_S, 1)
        cos_s = ar["timing_s"].get("spectral_generated", 0.0)
        proj["kaggle_proposal_cosines_s"] = round(cos_s / n_mol * QUERIES * KAGGLE_SLOWDOWN, 1)
    else:
        proj.update({"qualified_per_query": None, "kaggle_glacier_s": None, "kaggle_glacier_worst_s": round(20 * QUERIES * KAGGLE_GLACIER_S, 1),
                     "kaggle_proposal_cosines_s": None})
    extra = proj["kaggle_search_s"] + (proj["kaggle_glacier_s"] if proj["kaggle_glacier_s"] is not None else proj["kaggle_glacier_worst_s"]) + (proj["kaggle_proposal_cosines_s"] or 0.0)
    proj["kaggle_extra_s"] = round(extra, 1)
    proj["kaggle_extra_worst_glacier_s"] = round(proj["kaggle_search_s"] + proj["kaggle_glacier_worst_s"] + (proj["kaggle_proposal_cosines_s"] or 0.0), 1)
    proj["meets_target"] = bool(extra <= TARGET_S)
    out["projection"] = proj
    return out


# --------------------------------------------------------------------------------------------------------------- run

def session() -> dict:
    """The machine session a measurement belongs to: the kernel's boot id and release, the boot time, the host."""
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip() if Path("/proc/sys/kernel/random/boot_id").exists() else None
    up = float(Path("/proc/uptime").read_text().split()[0]) if Path("/proc/uptime").exists() else None
    return {"boot_id": boot_id, "kernel": os.uname().release, "host": os.uname().nodename,
            "booted": time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() - up)) if up else None, "measured": time.strftime("%Y-%m-%d %H:%M")}


def _done(d: Path, log_name: str) -> bool:
    if (Path(d) / "record.json").exists():
        log(f"{log_name}: reused {d} (its record exists)")
        return True
    return False


def _adapter_matches(adir: Path, cdir: Path, sdir: Path) -> bool:
    """An adapter output may be reused only when it ranked these candidates with this search's proposals."""
    from pipeline.formula_rank.stage import sha256
    if not (adir / "record.json").exists():
        return False
    r = json.loads((adir / "record.json").read_text())
    ok = (r.get("contract") == "ranked/v5" and r["input"]["candidates_sha256"] == sha256(cdir / "candidates.parquet")
          and r["input"]["search"]["proposals_sha256"] == sha256(sdir / "proposals.parquet"))
    if not ok:
        raise ValueError(f"{adir} ranked other candidates or proposals than {cdir} and {sdir}: remove it to run it again")
    log(f"adapter: reused {adir} (its candidates and proposals are these)")
    return True


def run(out: Path, record: Path, n: int, processes: int, torch_threads: int, recipe_depth: int = 3, reuse: bool = False) -> dict:
    """The correctness part of Step 1 (module docstring): the chains, the hidden view, the searches and the adapters at
    the recipe's setting, the invariants and the coverage. With `reuse`, an output already under `out` is read instead
    of run: a search only when its record matches this run's inputs and settings (isomer_search.stage.run's own
    check), an adapter only when it ranked these candidates with these proposals, the other stages when their record
    exists. The runtime decision is `profile`'s."""
    from pipeline.evaluation import catalog
    from pipeline.evaluation import hidden_view as HV
    from pipeline.formula import stage as formula
    from pipeline.formula_rank import stage as formula_rank
    from pipeline.formula_to_isomer import stage as formula_to_isomer
    from pipeline.formula_to_isomer.index import KEYS_FILE
    from pipeline.isomer_rank import generated
    from pipeline.isomer_rank import stage as rank_stage
    from pipeline.isomer_search import search as S
    from pipeline.isomer_search import stage as search_stage
    from pipeline.spectra import stage as spectra_step
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "glacier_cache"
    doc = json.loads(record.read_text()) if reuse and record.exists() else {}
    doc.pop("runtime_first_session", None)
    doc.update({"rule": __doc__.split("\n\n")[1].replace("\n", " "), "panel_rule": {"dataset": DATASET, "folds": list(FOLDS), "seed": SEED, "n": n,
                "order": "SHA-256 of the canonical JSON array [20261114, component_id], ascending; the group's primary case"},
                "inputs": {"evaluation": str(EVALUATION), "index": str(INDEX), "reference": str(REFERENCE), "ranker": str(RANKER), "glacier": str(GLACIER),
                           "mist": str(MIST), "stores": [str(d) for d in STORES if d.is_dir()], "glacier_cache": str(cache), "out": str(out)},
                "numerics": {"processes": processes, "torch_threads_mist": torch_threads, "search_worker_threads": 1}})
    pan = panel(n)
    cases = [p["case_id"] for p in pan]
    doc["panel"] = pan
    import pyarrow.compute as pc
    if not (reuse and (out / "queries.parquet").exists()):
        (out / "panel.txt").write_text("\n".join(cases) + "\n")
        q = pq.read_table(catalog.query_path(DATASET, root=EVALUATION))
        q = q.filter(pc.is_in(q.column("molecule_id"), value_set=pa.array(cases, q.schema.field("molecule_id").type)))
        pq.write_table(q, out / "queries.parquet")
    elif (out / "panel.txt").read_text().split() != cases:
        raise ValueError(f"{out} holds another panel's queries")
    q = pq.read_table(out / "queries.parquet")
    doc["queries"] = {"path": str(catalog.query_path(DATASET, root=EVALUATION)), "rows": int(q.num_rows), "molecules": len(set(q.column("molecule_id").to_pylist()))}
    if doc["queries"]["molecules"] != len(cases):
        raise RuntimeError(f"the panel's {len(cases)} cases have queries for {doc['queries']['molecules']} molecules")

    # the ordinary chain
    o = out / "ordinary"
    t1 = time.time()
    if not (reuse and _done(o / "spectra", "spectra")):
        spectra_step.run(out / "queries.parquet", o / "spectra", "raw", log=log)
    if not (reuse and _done(o / "formula", "formula")):
        formula.run(o / "spectra", o / "formula", processes=processes, log=log)
    if not (reuse and _done(o / "formula_rank", "formula_rank")):
        formula_rank.run(o / "formula", o / "spectra", o / "formula_rank", restrict_to=INDEX / KEYS_FILE, processes=processes, log=log)
    if not (reuse and _done(o / "formula_to_isomer", "formula_to_isomer")):
        formula_to_isomer.run(o / "formula_rank", o / "formula_to_isomer", index=INDEX, log=log)
    doc.setdefault("timing_s", {})["chain"] = round(time.time() - t1, 1)
    hide_t = out / "hide_twins.parquet"
    hide_n = out / "hide_noref.parquet"
    doc["hide"] = {"twins": twins_hide(cases, hide_t), "noref": HV.reference_hide(DATASET, hide_n, cases, root=EVALUATION, library=LIBRARY)}
    kw = ranking_kwargs(cache)
    if not (reuse and _done(o / "isomer_rank", "isomer_rank")):
        rank_stage.run(o / "formula_to_isomer", o / "spectra", o / "isomer_rank", reference=REFERENCE, hide=hide_t, log=log, threads=processes, processes=processes, **kw)

    # the hidden view
    h = out / "hidden"
    if reuse and _done(h / "formula_to_isomer", "hidden view"):
        hv = json.loads((h / "formula_to_isomer" / "record.json").read_text())
    else:
        hv = HV.build(o / "formula_rank", h / "formula_to_isomer", HV.hidden_keys(DATASET, EVALUATION, cases), index=INDEX, log=log)
    doc["hidden_view"] = hv["hidden_view"] | {"molecules_by_status": hv["counts"]["molecules_by_status"], "candidates": hv["counts"]["candidates"]}
    if not (reuse and _done(h / "isomer_rank", "isomer_rank (hidden)")):
        rank_stage.run(h / "formula_to_isomer", o / "spectra", h / "isomer_rank", reference=REFERENCE, hide=hide_n, log=log, threads=processes, processes=processes, **kw)

    # the searches and the adapter at the recipe's setting
    recipe = S.Config(depth=recipe_depth)  # the first recipe; a smaller depth only for a smoke run of this script
    doc["recipe"] = recipe.describe()
    doc["searches"], doc["invariants"], doc["runtime_run"] = {}, {}, {}
    for cond, ledger, hide in (("ordinary", "hashes", hide_t), ("hidden", "smiles", hide_n)):
        cdir = o / "formula_to_isomer" if cond == "ordinary" else h / "formula_to_isomer"
        base_dir = (o if cond == "ordinary" else h) / "isomer_rank"
        sdir = out / cond / f"isomer_search_d{recipe.depth}"
        srec = search_stage.run(cdir, o / "spectra", sdir, mist=MIST, config=recipe, processes=processes, torch_threads=torch_threads, ledger=ledger, log=log,
                                reuse=reuse)
        doc["searches"][cond] = {"status": srec["status"], "molecules_by_status": srec["counts"]["molecules_by_status"], "proposals": srec["counts"]["proposals"],
                                 "products": srec["counts"]["products"], "ledger": srec["counts"]["ledger"], "seeds_refused": _seeds_refused(sdir),
                                 "formula_statuses": _formula_statuses(sdir), "timing_s": srec["timing_s"], "host": srec.get("host"),
                                 "software": srec.get("software"), "git_commit": srec.get("git_commit")}
        adir = out / cond / f"isomer_rank_ens_d{recipe.depth}"
        if not (reuse and _adapter_matches(adir, cdir, sdir)):
            generated.run(cdir, sdir, o / "spectra", adir, reference=REFERENCE, hide=hide, log=log, threads=processes, processes=processes, **kw)
        pdir = out / cond / "isomer_rank_ens_cap0"
        if not (reuse and _adapter_matches(pdir, cdir, sdir)):
            generated.run(cdir, sdir, o / "spectra", pdir, reference=REFERENCE, hide=hide, log=log, threads=processes, processes=processes, cap=0, **kw)
        ar = json.loads((adir / "record.json").read_text())
        doc["invariants"][cond] = {"parity_with_expansion_disabled": parity(base_dir, pdir), "known_rows": known_rows(base_dir, adir),
                                   "adapter": {k: ar["counts"][k] for k in ("admission", "admitted", "qualified", "molecules_with_an_admitted_candidate")},
                                   "glacier_raised": {"known": ar["simulated"]["known"]["simulation"].get("raised"), "generated": ar["simulated"]["generated"]["raised"],
                                                      "generated_structures": ar["simulated"]["generated"]["structures"]},
                                   "searches_complete": srec["status"] == "complete"}
        doc["runtime_run"][f"{cond}_d{recipe.depth}"] = runtime(sdir, adir) | {"session_of_the_search": srec.get("session")}  # 32 workers: not the decision's
    doc["invariants"]["completeness"] = completeness(out / "ordinary" / f"isomer_search_d{recipe.depth}")
    doc["timing_s"]["run"] = round(time.time() - t0, 1)
    from pipeline.formula_to_isomer.index import git_commit
    doc["git_commit"] = git_commit()
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(doc, indent=1, default=_plain) + "\n")
    log(f"wrote {record}")
    return doc


def _adapter_on(cpus: list[int], kwargs: dict) -> None:
    """The ranking adapter in a process of its own, pinned to `cpus` before torch or any worker starts, so that every
    thread and process it makes runs on them."""
    os.sched_setaffinity(0, cpus)
    from pipeline.isomer_rank import generated
    generated.run(log=log, **kwargs)


def adapter_on_kaggle_cpus(kwargs: dict) -> list[int]:
    """generated.run(**kwargs) on KAGGLE_CPUS of this process's CPUs (the slowdown's baseline: the ranking stage pinned to
    four CPUs of this box); returns the CPUs."""
    from multiprocessing import get_context
    cpus = sorted(os.sched_getaffinity(0))[:KAGGLE_CPUS]
    p = get_context("spawn").Process(target=_adapter_on, args=(cpus, kwargs))
    p.start()
    p.join()
    if p.exitcode:
        raise RuntimeError(f"the ranking adapter on CPUs {cpus} failed (exit code {p.exitcode})")
    return cpus


def profile(out: Path, record: Path, processes: int, depths: list[int], torch_threads: int, reuse_searches: bool = False) -> dict:
    """The runtime profile the decision is taken from, measured in one session: the ordinary condition's search at
    every registered setting (depth 3, 2 and 1 at width 2), in production's form (no ledger), one worker per physical
    core (`processes`, the process pinned by the caller: taskset -c 0-15 on this box, whose CPUs i and i + 16 share a
    core), each followed by the ranking adapter in production's form (GLACIER for the qualified candidates only) on
    Kaggle's worker setting: four CPUs, four torch threads and four fingerprint processes. Every setting is measured, so
    that the record shows each; the decision is the first setting in the registered order whose projection meets the
    target. The proposals at depth 3 must equal `run`'s (another worker count, and the session before the box's reboot,
    change nothing). With `reuse_searches`, a search already under out/profile is read instead of run when its record
    names this machine session (refused otherwise) and this run's inputs and settings (the stage's own check); its wall
    time is the one recorded when it ran."""
    from pipeline.isomer_search import search as S
    from pipeline.isomer_search import stage as search_stage
    doc = json.loads(record.read_text())
    before = (doc.get("runtime_profile") or {}).get("settings", {})
    o = out / "ordinary"
    now = session()
    prof = {"rule": " ".join(profile.__doc__.split()), "processes": processes, "affinity": sorted(os.sched_getaffinity(0)),
            "load_average_before": os.getloadavg(), "session": now, "settings": {}}
    chosen = None
    for depth, width in FALLBACK:
        if depth not in depths:
            continue
        sdir = out / "profile" / f"isomer_search_d{depth}"
        reused = bool(reuse_searches and (sdir / "record.json").exists())
        if reused:
            was = json.loads((sdir / "record.json").read_text()).get("session") or {}
            if was.get("boot_id") != now["boot_id"]:
                raise ValueError(f"{sdir} was searched in another machine session ({was.get('boot_id')}): its timings are not read beside this session's")
        t1 = time.time()
        search_stage.run(o / "formula_to_isomer", o / "spectra", sdir, mist=MIST, config=S.Config(depth=depth, width=width), processes=processes,
                         torch_threads=torch_threads, ledger="none", log=log, reuse=reused)
        wall = before.get(f"d{depth}", {}).get("wall_s_search") if reused else round(time.time() - t1, 1)
        adir = out / "profile" / f"isomer_rank_ens_d{depth}"
        cpus = adapter_on_kaggle_cpus({"candidates": o / "formula_to_isomer", "search": sdir, "spectra": o / "spectra", "out": adir, "reference": REFERENCE,
                                       "hide": out / "hide_twins.parquet", "threads": KAGGLE_CPUS, "processes": KAGGLE_CPUS, "simulate": "qualified",
                                       **ranking_kwargs(out / "profile" / "glacier_cache")})
        r = runtime(sdir, adir)
        r["wall_s_search"] = wall
        r["search_reused"] = reused
        r["adapter"] = {"cpus": cpus, "torch_threads": KAGGLE_CPUS, "fingerprint_processes": KAGGLE_CPUS}
        main = o / f"isomer_search_d{depth}"
        if (main / "proposals.parquet").exists():
            r["proposals_equal_to_run"] = bool(pq.read_table(main / "proposals.parquet").equals(pq.read_table(sdir / "proposals.parquet")))
        prof["settings"][f"d{depth}"] = r
        if chosen is None and r["projection"]["meets_target"]:
            chosen = {"depth": depth, "width": width, "projection": r["projection"]}
    prof["load_average_after"] = os.getloadavg()
    doc["runtime_profile"] = prof
    doc["decision"] = {"order": [{"depth": d, "width": w} for d, w in FALLBACK], "taken_from": "runtime_profile", "chosen": chosen,
                       "outcome": "the first registered setting whose projection meets the target" if chosen else "cost failure: no registered setting meets the target"}
    record.write_text(json.dumps(doc, indent=1, default=_plain) + "\n")
    log(f"wrote {record}: {doc['decision']['outcome']} {chosen}")
    return doc


def _plain(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def _seeds_refused(sdir: Path) -> dict:
    out: dict = {}
    for r in pq.read_table(sdir / "molecules.parquet", columns=["seeds_refused"]).column("seeds_refused").to_pylist():
        for k, v in json.loads(r).items():
            out[k] = out.get(k, 0) + v
    return out


def _formula_statuses(sdir: Path) -> dict:
    out: dict = {}
    for r in pq.read_table(sdir / "molecules.parquet", columns=["formulas"]).column("formulas").to_pylist():
        for f in json.loads(r):
            out[f.get("status")] = out.get(f.get("status"), 0) + 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["run", "panel", "profile"])
    ap.add_argument("--out", default=str(OWN / "step1"))
    ap.add_argument("--record", default="pipeline/results/isomer_search/step1.json")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--depths", type=int, nargs="*", default=[3, 2, 1])
    ap.add_argument("--recipe-depth", type=int, default=3, help="the recipe's depth (3); smaller only to smoke-test this script")
    ap.add_argument("--reuse", action="store_true", help="read the outputs already under --out that match (run's docstring)")
    ap.add_argument("--reuse-searches", action="store_true", help="profile: read the profile's searches of this machine session (profile's docstring)")
    a = ap.parse_args()
    if a.command == "panel":
        print(json.dumps(panel(a.n), indent=1))
        return
    if a.command == "profile":
        profile(Path(a.out), Path(a.record), a.processes, a.depths, a.torch_threads, a.reuse_searches)
        return
    run(Path(a.out), Path(a.record), a.n, a.processes, a.torch_threads, a.recipe_depth, a.reuse)


if __name__ == "__main__":
    main()
