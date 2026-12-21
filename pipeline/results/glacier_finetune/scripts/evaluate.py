"""Reads a GLACIER checkpoint on the evaluation datasets' never-seen molecules, as the ranking stage would use it.

  .venv/bin/python -I pipeline/results/glacier_finetune/scripts/evaluate.py build            # the candidate tables
  .venv/bin/python -I pipeline/results/glacier_finetune/scripts/evaluate.py read CHECKPOINT --name NAME [--datasets ...] [--quick]
      [--energy 35 | --energy query] [--unseen-by-release] [--sample N] [--processes 2] [--threads 8]

The candidates are the default pipeline's saved lists (the capture of the study dataset "Answers at places 2 to 25":
every molecule of an evaluation dataset, its first 100 candidates by the ranking stage, each term's value, library
off, the set ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable). Only molecules the ranker
never saw are read (`trained_on` false); the fine-tune's training table leaves the same molecules out.

For each candidate the checkpoint's simulation ([M+H]+, QTOF, one energy) is compared with the molecule's query
spectra by the stage's own function (pipeline/isomer_rank/simulated.py: candidate_cosine). Three readings:

- the answer's value (the cosine of its simulation with the query spectra);
- how often the answer's value is above a candidate of the same formula;
- MRR@25 with the new value in place of the old one in the saved score (score + c * (new - old), c = 17.767, every
  other term and weight held), against the saved score, molecule by molecule. This is the stage's order among the
  first 100 candidates; a final reading runs the stage itself.

CHECKPOINT is a file written by train.py, or "release" for the public checkpoint (which must give the saved values).
Development datasets by default; the external check (CASMI) only when named, once, for a finished change.

--quick                 the answer and its 15 strongest rivals by the saved score (250 molecules of Public natural
                        products); MRR@25 is then the answer's place among those 16.
--energy query          each query spectrum against the simulation at its own collision energies (rounded to 5 eV, at
                        most 3, summed), instead of the stage's fixed 35 eV.
--unseen-by-release     only molecules that MassSpecGym does not hold. The release GLACIER trained on MassSpecGym, so a
                        molecule in it is one the release checkpoint has seen and the fine-tune (which leaves the
                        evaluation molecules out) has not: on those the comparison favours the release checkpoint.
--sample N              at most N molecules per dataset (seeded).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.isomer_rank import simulated as S  # noqa: E402

CAPTURE = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")
MOLECULES = INPUTS / "answers_at_places_2_to_25" / "dataset" / "all_molecules.parquet"
EVALSET = OUT / "glacier_finetune" / "evalset"
READINGS = OUT / "glacier_finetune" / "readings"
DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
EXTERNAL = ("casmi2022_transfer", "casmi2017")
C = 17.767  # GLACIER's weight in the saved score
QUICK_RIVALS, QUICK_PUBLIC = 15, 250
MAX_QUERY_ENERGIES = 3
PARTS = ("all", "C,H,O only", "not in MassSpecGym", "not in MassSpecGym, C,H,O only", "in MassSpecGym")


def build(datasets) -> None:
    import pandas as pd
    from rdkit import Chem
    from pipeline.evaluation import catalog
    from pipeline.glacier._chem import normalize_smiles
    EVALSET.mkdir(parents=True, exist_ok=True)
    mol = pd.read_parquet(MOLECULES)
    record = {}
    for ds in datasets:
        c = pd.read_parquet(CAPTURE / ds / "candidates.parquet", columns=["molecule_id", "key", "smiles", "formula_key", "score", "raw_glacier",
                                                                           "shortlisted", "rank", "is_answer"])
        m = mol[(mol.source_dataset == ds) & ~mol.trained_on.astype(bool)]
        c = c[c.molecule_id.isin(set(m.molecule_id)) & c.shortlisted].merge(m[["molecule_id", "fold"]], on="molecule_id")
        cap = json.loads((CAPTURE / ds / "capture.json").read_text())
        spectra, counts = S.query_spectra(cap["inputs"]["spectra"], sorted(set(c.molecule_id)))
        ids = sorted(set(c.molecule_id))
        with_spectrum = {ids[i] for i in spectra}
        c["comparable"] = c.molecule_id.isin(with_spectrum)
        canon = {s: normalize_smiles(s) for s in set(c.smiles)}
        c["glacier_smiles"] = c.smiles.map(canon)
        ans = c[c.is_answer].drop_duplicates("molecule_id").set_index("molecule_id")
        cho = {k: ({a.GetSymbol() for a in Chem.MolFromSmiles(s).GetAtoms()} <= {"C", "O"}) for k, s in ans.smiles.items()}
        c["answer_cho_only"] = c.molecule_id.map(cho)
        pop = catalog.population(ds, root=INPUTS / "evaluation")  # the release GLACIER trained on MassSpecGym: a molecule in it is one it has seen
        c["in_massspecgym"] = c.molecule_id.map(dict(zip(pop.case_id, pop.in_massspecgym_any_split.astype(bool)))).fillna(False).astype(bool)
        c.to_parquet(EVALSET / f"{ds}.parquet", index=False)
        record[ds] = {"never_seen_molecules": int(len(m)), "with_candidates": int(c.molecule_id.nunique()), "answer_among_the_100": int(len(ans)),
                      "with_a_comparable_spectrum": int(len(with_spectrum)), "candidates": int(len(c)), "spectra": cap["inputs"]["spectra"],
                      "answers_cho_only": int(sum(cho.values())),
                      "molecules_not_in_massspecgym": int(c.drop_duplicates("molecule_id").in_massspecgym.eq(False).sum())}
        print(ds, record[ds], flush=True)
    old = json.loads((EVALSET / "record.json").read_text()) if (EVALSET / "record.json").exists() else {}
    (EVALSET / "record.json").write_text(json.dumps({**old, **record}, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------- simulations
_NET = None


def _init(checkpoint: str, threads: int) -> None:
    global _NET
    import torch
    torch.set_num_threads(threads)
    _NET = load_net(checkpoint)


def load_net(checkpoint: str):
    from model import TrainableGLACIER
    from pipeline import glacier as G
    return TrainableGLACIER.from_release(G.CHECKPOINT) if checkpoint == "release" else TrainableGLACIER.load(checkpoint)


def simulate(net, smiles: list, energy: float, batch: int = 16) -> dict:
    """{GLACIER smiles: (m/z, intensity)}: each structure's merged [M+H]+ spectrum at `energy` (QTOF), its 256 strongest peaks."""
    import warnings
    import torch
    from model import features_of, merged, prepare
    from pipeline.glacier import strongest
    out = {}
    feats = []
    for s in smiles:
        try:
            feats.append((s, features_of(s)))
        except Exception:  # noqa: BLE001  a structure GLACIER cannot featurise scores 0, as in the stage
            out[s] = (np.zeros(0), np.zeros(0))
    feats.sort(key=lambda x: x[1]["g"]["num_atoms"])
    for a in range(0, len(feats), batch):
        part = feats[a:a + batch]
        b = prepare([f for _, f in part], [energy] * len(part), [S.ADDUCT] * len(part), [S.INSTRUMENT] * len(part))
        with torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m, i, counts = net.spectrum_rows(b)
        for j, (s, _) in enumerate(part):
            out[s] = strongest(*merged(net, m[j], i[j], counts[j]))
    return out


def _work(task):
    smiles, energy = task
    return simulate(_NET, smiles, energy)


def simulate_many(checkpoint: str, smiles: list, energy: float, processes: int, threads: int, log=print) -> dict:
    smiles = sorted(set(smiles))
    tasks = [(smiles[i:i + 256], energy) for i in range(0, len(smiles), 256)]
    out, t0 = {}, time.time()
    if processes <= 1:
        _init(checkpoint, threads)
        for k, t in enumerate(tasks):
            out.update(_work(t))
            if k % 20 == 19:
                log(f"  simulated {len(out):,} of {len(smiles):,}, {time.time() - t0:.0f} s")
        return out
    with mp.get_context("spawn").Pool(processes, initializer=_init, initargs=(checkpoint, threads)) as pool:
        for k, part in enumerate(pool.imap_unordered(_work, tasks)):
            out.update(part)
            if k % 20 == 19:
                log(f"  simulated {len(out):,} of {len(smiles):,}, {time.time() - t0:.0f} s")
    return out


# ---------------------------------------------------------------------------------------------------- the reading
SAMPLE = None  # --sample N: at most N molecules per dataset (seeded), after the other filters


def load(ds: str, quick: bool = False, unseen_by_release: bool = False):
    """(candidates, {molecule_id: comparable spectra}) of a dataset's never-seen molecules with a comparable spectrum.
    `unseen_by_release`: only the molecules that MassSpecGym does not hold (the release GLACIER trained on it)."""
    import pandas as pd
    c = pd.read_parquet(EVALSET / f"{ds}.parquet")
    c = c[c.comparable & c.glacier_smiles.notna()].copy()
    if unseen_by_release:
        c = c[~c.in_massspecgym]
    if SAMPLE:
        ids = sorted(set(c.molecule_id))
        c = c[c.molecule_id.isin(set(np.random.default_rng(1).permutation(ids)[:SAMPLE]))]
    if quick:
        has = set(c.molecule_id[c.is_answer])
        c = c[c.molecule_id.isin(has)]
        if ds == "public_natural_products":
            ids = sorted(set(c.molecule_id))
            keep = set(np.random.default_rng(0).permutation(ids)[:QUICK_PUBLIC])
            c = c[c.molecule_id.isin(keep)]
        c["_r"] = c.groupby("molecule_id").score.rank(ascending=False, method="first")
        ans_r = c[c.is_answer].set_index("molecule_id")["_r"]
        c = c[c.is_answer | (c["_r"] <= QUICK_RIVALS + (c.molecule_id.map(ans_r) <= QUICK_RIVALS))].drop(columns="_r")
    record = json.loads((EVALSET / "record.json").read_text())[ds]
    ids = sorted(set(c.molecule_id))
    spectra, _ = S.query_spectra(record["spectra"], ids)
    return c, {ids[i]: v for i, v in spectra.items()}


def query_energies(ds: str, ids: list) -> dict:
    """{molecule_id: [(comparable spectrum, its energies in eV), ...]}: the stage's comparable spectra (S.query_spectra's
    rule and order) with each spectrum's collision energies, rounded to 5 eV, at most MAX_QUERY_ENERGIES of them
    (no energy on record: the stage's fixed energy)."""
    import pyarrow.parquet as pq
    from clean.adducts import norm_adduct
    record = json.loads((EVALSET / "record.json").read_text())[ds]
    t = pq.read_table(record["spectra"], columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"],
                      filters=[("molecule_id", "in", list(ids))]).to_pydict()
    out: dict = {}
    for m, a, pm, mz, it, e in zip(*(t[k] for k in ("molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"))):
        a = norm_adduct(a)
        if a not in S.FAMILY:
            continue
        c = S.comparable(mz, it, pm, a)
        if c is None:
            continue
        e = sorted({float(5 * round(x / 5)) for x in (e or []) if x is not None and np.isfinite(x) and 0 < x <= 200})
        if len(e) > MAX_QUERY_ENERGIES:
            e = [e[i] for i in np.linspace(0, len(e) - 1, MAX_QUERY_ENERGIES).round().astype(int)]
        out.setdefault(m, []).append((c, tuple(e) or (S.ENERGY,)))
    return out


def summed(parts: list):
    """The sum of simulations (m/z, intensity) on GLACIER's 0.01 Da bins; a bin's m/z is its strongest part's."""
    parts = [x for x in parts if len(x[0])]
    if len(parts) <= 1:
        return parts[0] if parts else (np.zeros(0), np.zeros(0))
    mz, it = np.concatenate([x[0] for x in parts]), np.concatenate([x[1] for x in parts])
    b = np.floor(mz * (149999 / 1500.0)).astype(np.int64)
    o = np.lexsort((-it, b))
    b, mz, it = b[o], mz[o], it[o]
    first = np.r_[True, b[1:] != b[:-1]]
    return mz[first], np.add.reduceat(it, np.flatnonzero(first))


def values_at_query_energies(c, energies: dict, sims: dict) -> np.ndarray:
    """GLACIER's value with each query spectrum compared with the simulation at that spectrum's own energies (summed)."""
    empty = (np.zeros(0), np.zeros(0))
    out = []
    for m, s in zip(c.molecule_id, c.glacier_smiles):
        v = []
        for (cut, mz, w, shift), e in energies[m]:
            sm, si = summed([sims.get((s, x), empty) for x in e])
            v.append(S.cosine(cut, mz, w, sm + shift, si))
        out.append(float(np.mean(v)))
    return np.array(out)


def values(c, spectra: dict, sims: dict) -> np.ndarray:
    empty = (np.zeros(0), np.zeros(0))
    return np.array([S.candidate_cosine(spectra[m], *sims.get(s, empty)) for m, s in zip(c.molecule_id, c.glacier_smiles)])


def reading(c, n_molecules: int | None = None, seed: int = 0) -> dict:
    """The three readings of a candidate table with the columns raw_glacier (old) and new."""
    import pandas as pd
    c = c.copy()
    c["score_new"] = c.score + C * (c.new - c.raw_glacier)
    rows = []
    for m, g in c.groupby("molecule_id", sort=True):
        a = g[g.is_answer]
        if not len(a):
            rows.append({"molecule_id": m, "cho": bool(g.answer_cho_only.iloc[0]) if g.answer_cho_only.notna().any() else False, "found": False,
                         "msg": bool(g.in_massspecgym.iloc[0]), "rr_old": 0.0, "rr_new": 0.0})
            continue
        a = a.iloc[0]
        rivals = g[~g.is_answer]
        same = rivals[rivals.formula_key == a.formula_key]
        p_old = 1 + int((rivals.score > a.score).sum())
        p_new = 1 + int((rivals.score_new > a.score_new).sum())
        beat = lambda col: float(((a[col] > same[col]).sum() + 0.5 * (a[col] == same[col]).sum()) / len(same)) if len(same) else np.nan  # noqa: E731
        rows.append({"molecule_id": m, "cho": bool(a.answer_cho_only), "found": True, "msg": bool(a.in_massspecgym), "rr_old": 1 / p_old if p_old <= 25 else 0.0,
                     "rr_new": 1 / p_new if p_new <= 25 else 0.0, "first_old": p_old == 1, "first_new": p_new == 1, "value_old": float(a.raw_glacier),
                     "value_new": float(a.new), "beats_old": beat("raw_glacier"), "beats_new": beat("new"), "rivals_same_formula": int(len(same))})
    t = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)

    def part(t):
        if not len(t):
            return {"molecules": 0}
        d = (t.rr_new - t.rr_old).to_numpy()
        boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        f = t[t.found]
        return {"molecules": int(len(t)), "mrr25_old": round(float(t.rr_old.mean()), 4), "mrr25_new": round(float(t.rr_new.mean()), 4),
                "difference": round(float(d.mean()), 4), "interval": [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)],
                "first_gained": int((f.first_new & ~f.first_old).sum()), "first_lost": int((~f.first_new & f.first_old).sum()),
                "answer_value_old": round(float(f.value_old.mean()), 4), "answer_value_new": round(float(f.value_new.mean()), 4),
                "beats_same_formula_old": round(float(f.beats_old.mean()), 4), "beats_same_formula_new": round(float(f.beats_new.mean()), 4)}
    return {"all": part(t), "C,H,O only": part(t[t.cho]), "other elements": part(t[~t.cho]), "not in MassSpecGym": part(t[~t.msg]),
            "not in MassSpecGym, C,H,O only": part(t[~t.msg & t.cho]), "in MassSpecGym": part(t[t.msg])}, t


def read(checkpoint: str, name: str, datasets, quick: bool, energy, processes: int, threads: int, log=print, unseen_by_release: bool = False) -> dict:
    """`energy`: eV, or "query": each query spectrum against the simulation at its own energies."""
    if energy == "query":
        return read_at_query_energies(checkpoint, name, datasets, quick, processes, threads, log, unseen_by_release)
    energy = float(energy)
    return _read(checkpoint, name, datasets, quick, energy, processes, threads, log, unseen_by_release)


def read_at_query_energies(checkpoint, name, datasets, quick, processes, threads, log, unseen_by_release) -> dict:
    import pandas as pd
    out_dir = READINGS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {ds: load(ds, quick, unseen_by_release) for ds in datasets}
    tables = {ds: v for ds, v in tables.items() if len(v[0])}
    tag = ("_quick" if quick else "") + ("_unseen_by_release" if unseen_by_release else "") + (f"_sample{SAMPLE}" if SAMPLE else "")
    en = {ds: query_energies(ds, sorted(set(c.molecule_id))) for ds, (c, _) in tables.items()}
    need: dict = {}
    for ds, (c, _) in tables.items():
        for m, g in c.groupby("molecule_id"):
            for e in {x for _, es in en[ds][m] for x in es}:
                need.setdefault(e, set()).update(g.glacier_smiles)
    log(f"{name}: simulations at the query spectra's energies: " + ", ".join(f"{e:g} eV: {len(v):,}" for e, v in sorted(need.items())))
    sims = {}
    for e, smiles in sorted(need.items()):
        for sm, v in simulate_many(checkpoint, sorted(smiles), e, processes, threads, log).items():
            sims[(sm, e)] = v
    result, per, parts = {}, [], []
    for ds, (c, _) in tables.items():
        c["new"] = values_at_query_energies(c, en[ds], sims)
        result[ds], t = reading(c)
        per.append(t.assign(dataset=ds)); parts.append(c.assign(molecule_id=ds + ":" + c.molecule_id))
        for k in PARTS:
            log(f"  {ds} | {k}: " + json.dumps(result[ds][k]))
    if len(tables) > 1:
        result["together"], _ = reading(pd.concat(parts))
        for k in PARTS:
            log(f"  together | {k}: " + json.dumps(result["together"][k]))
    result["setting"] = {"checkpoint": checkpoint, "energy": "each query spectrum's own energies (rounded to 5 eV; summed when several)", "quick": quick,
                         "datasets": list(tables), "simulations": int(sum(len(v) for v in need.values())), "largest_difference_from_the_saved_value": None}
    (out_dir / f"reading{tag}_{'_'.join(d[:6] for d in tables)}_query_energies.json").write_text(json.dumps(result, indent=1) + "\n")
    pd.concat(per).to_parquet(out_dir / f"per_molecule{tag}_{'_'.join(d[:6] for d in tables)}_query_energies.parquet", index=False)
    return result


def _read(checkpoint: str, name: str, datasets, quick: bool, energy: float, processes: int, threads: int, log=print, unseen_by_release: bool = False) -> dict:
    import pandas as pd
    out_dir = READINGS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {ds: load(ds, quick, unseen_by_release) for ds in datasets}
    tables = {ds: v for ds, v in tables.items() if len(v[0])}
    datasets = list(tables)
    tag = ("_quick" if quick else "") + ("_unseen_by_release" if unseen_by_release else "") + (f"_sample{SAMPLE}" if SAMPLE else "")
    smiles = sorted({s for c, _ in tables.values() for s in c.glacier_smiles})
    log(f"{name}: {len(smiles):,} structures to simulate at {energy} eV ({'quick' if quick else 'whole'}; {', '.join(datasets)})")
    sims = simulate_many(checkpoint, smiles, energy, processes, threads, log)
    result, per = {}, []
    for ds, (c, spectra) in tables.items():
        c["new"] = values(c, spectra, sims)
        result[ds], t = reading(c)
        t["dataset"] = ds
        per.append(t)
        c[["molecule_id", "key", "is_answer", "raw_glacier", "new"]].to_parquet(out_dir / f"{ds}{tag}_{energy:g}eV_values.parquet", index=False)
        for k in PARTS:
            log(f"  {ds} | {k}: " + json.dumps(result[ds][k]))
    if len(datasets) > 1:
        allc = pd.concat([c.assign(molecule_id=ds + ":" + c.molecule_id) for ds, (c, _) in tables.items()])
        result["together"], _ = reading(allc)
        for k in PARTS:
            log(f"  together | {k}: " + json.dumps(result["together"][k]))
    result["setting"] = {"checkpoint": checkpoint, "energy": energy, "quick": quick, "datasets": list(datasets), "structures": len(smiles),
                         "largest_difference_from_the_saved_value": float(max(float((c.new - c.raw_glacier).abs().max()) for c, _ in tables.values()))}
    (out_dir / f"reading{tag}_{'_'.join(d[:6] for d in datasets)}_{energy:g}eV.json").write_text(json.dumps(result, indent=1) + "\n")
    pd.concat(per).to_parquet(out_dir / f"per_molecule{tag}_{'_'.join(d[:6] for d in datasets)}_{energy:g}eV.parquet", index=False)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--datasets", nargs="+", default=list(DEV))
    r = sub.add_parser("read")
    r.add_argument("checkpoint")
    r.add_argument("--name", required=True)
    r.add_argument("--datasets", nargs="+", default=list(DEV))
    r.add_argument("--quick", action="store_true")
    r.add_argument("--unseen-by-release", action="store_true", help="only the molecules MassSpecGym does not hold")
    r.add_argument("--sample", type=int, default=None, help="at most N molecules per dataset (seeded)")
    r.add_argument("--energy", default=S.ENERGY, help='eV, or "query": each query spectrum against the simulation at its own energies')
    r.add_argument("--processes", type=int, default=2)
    r.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    if args.cmd == "build":
        build(args.datasets)
    else:
        global SAMPLE
        SAMPLE = args.sample
        res = read(args.checkpoint, args.name, args.datasets, args.quick, args.energy, args.processes, args.threads, unseen_by_release=args.unseen_by_release)
        print("largest difference from the saved value:", res["setting"]["largest_difference_from_the_saved_value"])


if __name__ == "__main__":
    main()
