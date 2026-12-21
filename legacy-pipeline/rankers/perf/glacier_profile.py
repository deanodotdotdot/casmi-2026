"""GLACIER's per-simulation cost split into its parts, and what batching and thread counts do to its values
(results/rankers/perf/README.md).

  build/rankers/perf/venv/bin/python rankers/perf/glacier_profile.py plan --inputs build/rankers/perf/runs/before_40/inputs.pkl
  build/rankers/perf/venv/bin/python rankers/perf/glacier_profile.py split --inputs ... --n 300 [--threads 4]
  build/rankers/perf/venv/bin/python rankers/perf/glacier_profile.py variants --inputs ... --n 300

`plan` counts the simulations the scorer asks for (GlacierScorer.score's plan: the chosen candidates of each molecule
times the adducts of its comparable spectra, one per distinct (SMILES, adduct, energy)). `split` runs a seeded sample of
them one at a time as the scorer does (batch 1) with timers around each part of predict_mol and forward, checks that
the timed path gives exactly the scorer's values, and runs torch's profiler over the same sample. `variants` computes the
sample's simulations under other settings (batches per molecule, other thread counts) and compares each kept
simulation (the STORE_TOP strongest merged peaks) with batch 1 at 4 threads: bit-identical, or the largest differences.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

OUT = ROOT / "build" / "rankers" / "perf"


def load_inputs(path):
    from predict.scorers import MoleculeInput
    d = pickle.load(open(path, "rb"))
    return [MoleculeInput(m["molecule_id"], m["rows"], m["keys"], m["smiles"], tier_b=m["tier_b"]) for m in d["molecules"]]


def plan_pairs(molecules, g=100):
    """The scorer's plan: [(molecule_id, smiles, adduct, energy key)] in its order, before deduplication."""
    from predict.scorers.glacier import _scorer as S
    sc = S.GlacierScorer()
    out = []
    for m in molecules:
        spectra = S.measured_spectra(m.rows)
        idx = sc.chosen(m, g) if spectra else []
        out += [(m.molecule_id, m.smiles[i], sp.adduct, S._ekey(sp.energy)) for i in idx for sp in spectra]
    return out


def plan(args) -> None:
    mols = load_inputs(args.inputs)
    pairs = plan_pairs(mols, args.g)
    uniq = list(dict.fromkeys((s, a, e) for _, s, a, e in pairs))
    by_mol = defaultdict(set)
    for mid, s, a, e in pairs:
        by_mol[mid].add((s, a, e))
    rec = {"molecules": len(mols), "molecules_with_simulations": sum(1 for v in by_mol.values() if v), "pairs_before_dedup": len(pairs),
           "simulations": len(uniq), "by_adduct": dict(Counter(a for _, a, _ in uniq)),
           "distinct_smiles": len({s for s, _, _ in uniq}),
           "simulations_shared_by_two_or_more_molecules": sum(1 for k, c in Counter(k for v in by_mol.values() for k in v).items() if c > 1)}
    print(json.dumps(rec, indent=1))


def sample(args, mols):
    pairs = plan_pairs(mols, args.g)
    uniq = list(dict.fromkeys((s, a, e) for _, s, a, e in pairs))
    rng = np.random.default_rng(args.seed)
    pick = sorted(rng.choice(len(uniq), size=min(args.n, len(uniq)), replace=False).tolist())
    return [uniq[i] for i in pick], pairs


class Timer:
    def __init__(self):
        self.t = defaultdict(float)

    def __call__(self, name):
        timer = self

        class _C:
            def __enter__(self):
                self.t0 = time.perf_counter()

            def __exit__(self, *a):
                timer.t[name] += time.perf_counter() - self.t0
        return _C()


def timed_simulate(model, smiles, energy, adduct, T: Timer, instrument="QTOF"):
    """predict.scorers.glacier.simulate for one pair at batch 1, with timers around its parts; returns (mz, intensity)
    as the scorer keeps them (strongest), or None."""
    import torch
    from rdkit import Chem
    from predict.scorers.glacier import merge_rows
    from predict.scorers.glacier import _chem as common
    from predict.scorers.glacier import _nn as nn_utils
    from predict.scorers.glacier._chem import AtomTable, normalize_smiles
    from predict.scorers.glacier._scorer import strongest
    device = "cpu"
    with T("normalize"):
        canon = normalize_smiles(smiles)
        if canon is None:
            return None
        n_atoms = Chem.MolFromSmiles(canon).GetNumAtoms()
    self = model
    with T("featurize"):
        instruments = torch.tensor([common.instrument2onehot_pos[instrument]], dtype=torch.float)
        adducts = torch.tensor([common.ion2onehot_pos[adduct]], dtype=torch.float)
        collision_engs = torch.tensor([energy], dtype=torch.float)
        mol = Chem.MolFromSmiles(canon)
        adj = torch.from_numpy(Chem.rdmolops.GetAdjacencyMatrix(mol, useBO=True)).float()
        gf = self.tree_processor.create_graphormer_input(mol=mol, multi_hop_max_dist=self.tree_processor.multi_hop_max_dist)
        num_atoms = torch.tensor([gf["num_atoms"]], dtype=torch.long)
        nn_ = gf["x"].shape[0]
        md = gf["edge_input"].shape[2]
        x_batch = torch.zeros([1, nn_, gf["x"].shape[1]], dtype=torch.float32)
        attn_bias = torch.full([1, nn_ + 1, nn_ + 1], -99999, dtype=torch.float32)
        aet = torch.zeros([1, nn_, nn_, gf["attn_edge_type"].shape[2]], dtype=torch.float32)
        sp = torch.zeros([1, nn_, nn_], dtype=torch.long)
        deg = torch.zeros([1, nn_], dtype=torch.long)
        ei = torch.zeros([1, nn_, nn_, md, gf["attn_edge_type"].shape[2]], dtype=torch.float32)
        x_batch[0, :nn_] = gf["x"]
        attn_bias[0, :nn_ + 1, :nn_ + 1] = gf["attn_bias"]
        aet[0, :nn_, :nn_] = gf["attn_edge_type"]
        sp[0, :nn_, :nn_] = gf["spatial_pos"]
        deg[0, :nn_] = gf["degree"]
        ei[0, :nn_, :nn_, :md] = gf["edge_input"]
        gbatch = {"x": x_batch, "attn_bias": attn_bias, "attn_edge_type": aet, "spatial_pos": sp, "degree": deg, "edge_input": ei}
        mx = int(num_atoms.max())
        adj_b = torch.zeros([1, mx, mx], dtype=torch.float32)
        adj_b[0, :adj.shape[0], :adj.shape[1]] = adj
        shift = torch.tensor([[common.ion2mass[adduct], -common.ELECTRON_MASS if common.is_positive_adduct(adduct) else common.ELECTRON_MASS]])
        eng = AtomTable(canon)
        masses = torch.nn.utils.rnn.pad_sequence([torch.from_numpy(eng.atom_weights_h)], batch_first=True)
        root_form_vecs = torch.stack([torch.from_numpy(common.formula_to_dense(common.form_from_smi(canon)))])
        atom_hs = torch.nn.utils.rnn.pad_sequence([torch.tensor(eng.atom_hs)], batch_first=True)
        total_hs = torch.tensor([eng.total_hs], dtype=torch.long)
        afv = [common.formula_to_dense(f"{s}H{h}") for s, h in zip(eng.atom_symbols, torch.tensor(eng.atom_hs))]
        afv_p = torch.nn.utils.rnn.pad_sequence([torch.from_numpy(np.stack(afv, axis=0))], batch_first=True)
        atom_form_vecs = nn_utils.pack_padded_tensor(afv_p, lengths=num_atoms)
    with torch.inference_mode():
        with T("fwd_graph_encoder"):
            emb = self.molecular_embedding(adducts, collision_engs, gbatch, instruments)
            root_tokens, nodes = emb["root_tokens"], emb["node_embeddings"]
        with T("fwd_breakpoint_decoder"):
            pred = self.breakpoint_forward(nodes, root_tokens, num_atoms, root_form_vecs, last_only=True)
        with T("fwd_dag_breakpoints"):
            bps = self.breakpoint_inference(pred["frag_logits"][-1], pred["frag_card_logits"][-1], num_atoms)
        with T("fwd_dag_reachability"):
            frags, counts = self.breakpoints_to_patterns(bps, adj_b, num_atoms)
            frags = nn_utils.pack_padded_tensor(frags, counts).bool()
        with T("fwd_intensity_decoder"):
            inten = self.inten_calculation(root_tokens, nodes, frags, counts, root_form_vecs, atom_form_vecs, num_atoms, atom_hs, total_hs, adj_b,
                                           shift, masses, collision_engs=collision_engs,
                                           bond_feats=gbatch["attn_edge_type"] if self.inten_broken_bond_feats else None)
        with T("assemble"):
            out = self._assemble_spec_frag({"inten_pred_end_to_end": inten, "frags_pred": {"fragments": frags, "fragment_count": counts}}, shift)
    with T("postprocess"):
        spec = out["spec"][0].detach().cpu().numpy().astype(np.float64)
        mz, it = merge_rows(spec[:, 0], spec[:, 1], float(model.upper_limit), int(model.num_bins))
        res = strongest(mz, it)
    T.t["fragments"] += int(counts[0])
    T.t["atoms"] += n_atoms
    return res


def split(args) -> None:
    import torch
    from predict.scorers.glacier import load, simulate
    from predict.scorers.glacier._scorer import LOCAL_CHECKPOINT, strongest
    mols = load_inputs(args.inputs)
    pick, _ = sample(args, mols)
    model = load(LOCAL_CHECKPOINT, threads=args.threads)
    # warm-up
    for s, a, e in pick[:5]:
        simulate(model, [s], [e], a, "QTOF", batch_size=1)
    T = Timer()
    t0 = time.perf_counter()
    timed = [timed_simulate(model, s, e, a, T) for s, a, e in pick]
    wall_timed = time.perf_counter() - t0
    t0 = time.perf_counter()
    ref = []
    for s, a, e in pick:
        sim = simulate(model, [s], [e], a, "QTOF", batch_size=1)[0]
        ref.append(None if sim is None else strongest(sim.mz, sim.intensity))
    wall_ref = time.perf_counter() - t0
    same = sum((x is None and y is None) or (x is not None and y is not None and np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]))
               for x, y in zip(timed, ref))
    n = len(pick)
    parts = {k: round(1000 * v / n, 3) for k, v in T.t.items() if k not in ("fragments", "atoms")}
    rec = {"threads": args.threads, "torch": torch.__version__, "torch_threads": torch.get_num_threads(), "sample": n,
           "timed_equals_scorer": f"{same} of {n}", "ms_per_simulation_scorer_path": round(1000 * wall_ref / n, 2),
           "ms_per_simulation_timed_path": round(1000 * wall_timed / n, 2), "parts_ms_per_simulation": parts,
           "mean_fragments": round(T.t["fragments"] / n, 1), "mean_heavy_atoms": round(T.t["atoms"] / n, 1)}
    if args.torch_profile:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU], record_shapes=False) as prof:
            for s, a, e in pick[: min(n, 100)]:
                simulate(model, [s], [e], a, "QTOF", batch_size=1)
        table = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=40)
        (OUT / f"glacier_torch_profile_t{args.threads}.txt").write_text(table)
        rec["torch_profile"] = str(OUT / f"glacier_torch_profile_t{args.threads}.txt")
    print(json.dumps(rec, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(rec, indent=1) + "\n")


def compare_sims(a, b) -> dict:
    same = 0
    max_abs_mz = max_rel_it = 0.0
    shape_diff = 0
    for x, y in zip(a, b):
        if x is None or y is None:
            same += x is None and y is None
            continue
        if np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]):
            same += 1
            continue
        if len(x[0]) != len(y[0]) or not np.array_equal(x[0], y[0]):
            shape_diff += 1
            continue
        max_rel_it = max(max_rel_it, float(np.max(np.abs(x[1] - y[1]) / np.maximum(np.abs(y[1]), 1e-12))))
    return {"bit_identical": same, "of": len(a), "peak_lists_differ": shape_diff, "max_rel_intensity_diff_same_peaks": max_rel_it}


def run_setting(model, pick, by_mol, batch: str):
    from predict.scorers.glacier import simulate
    from predict.scorers.glacier._scorer import strongest
    res = {}
    t0 = time.perf_counter()
    if batch == "1":
        for k in pick:
            s, a, e = k
            sim = simulate(model, [s], [e], a, "QTOF", batch_size=1)[0]
            res[k] = None if sim is None else strongest(sim.mz, sim.intensity)
    else:  # one batch per molecule and adduct (the molecule's chosen candidates), as a batched scorer would run them
        bs = int(batch)
        for mid, keys in by_mol.items():
            for a in sorted({k[1] for k in keys}):
                ks = [k for k in keys if k[1] == a]
                sims = simulate(model, [k[0] for k in ks], [k[2] for k in ks], a, "QTOF", batch_size=bs)
                for k, sim in zip(ks, sims):
                    res[k] = None if sim is None else strongest(sim.mz, sim.intensity)
    return res, time.perf_counter() - t0


def variants(args) -> None:
    import torch
    from predict.scorers.glacier import load
    from predict.scorers.glacier._scorer import LOCAL_CHECKPOINT
    mols = load_inputs(args.inputs)
    pairs = plan_pairs(mols, args.g)
    # whole molecules, so that a batch is a molecule's chosen candidates: the first molecules with simulations up to n
    by_mol = defaultdict(list)
    seen = set()
    for mid, s, a, e in pairs:
        if (s, a, e) not in seen:
            seen.add((s, a, e))
            by_mol[mid].append((s, a, e))
    keep, total = {}, 0
    for mid, ks in by_mol.items():
        if total >= args.n:
            break
        keep[mid] = ks
        total += len(ks)
    pick = [k for ks in keep.values() for k in ks]
    model = load(LOCAL_CHECKPOINT, threads=4)
    run_setting(model, pick[:5], {}, "1")  # warm-up
    base, t_base = run_setting(model, pick, keep, "1")
    rec = {"torch": torch.__version__, "simulations": len(pick), "molecules": len(keep), "reference": "batch 1, 4 threads",
           "reference_ms": round(1000 * t_base / len(pick), 2), "settings": {}}
    for threads, batch in [(4, "8"), (4, "32"), (4, "1"), (1, "1"), (2, "1"), (3, "1"), (8, "1")]:
        torch.set_num_threads(threads)
        res, t = run_setting(model, pick, keep, batch)
        c = compare_sims([res[k] for k in pick], [base[k] for k in pick])
        rec["settings"][f"threads {threads}, batch {batch}"] = {"ms_per_simulation": round(1000 * t / len(pick), 2), **c}
        print(f"threads {threads}, batch {batch}: {rec['settings'][f'threads {threads}, batch {batch}']}", flush=True)
    torch.set_num_threads(4)
    if args.save:
        with open(OUT / "glacier_variant_sims.pkl", "wb") as f:
            pickle.dump({"pick": pick, "base": base}, f)
    print(json.dumps(rec, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(rec, indent=1) + "\n")


def recheck(args) -> None:
    """The saved batch-1 simulations of `variants --save` recomputed with the current code (batch 1, 4 threads): bit
    identity and the time per simulation."""
    import torch
    from predict.scorers.glacier import load
    from predict.scorers.glacier._scorer import LOCAL_CHECKPOINT
    d = pickle.load(open(OUT / "glacier_variant_sims.pkl", "rb"))
    pick, base = d["pick"], d["base"]
    model = load(LOCAL_CHECKPOINT, threads=4)
    run_setting(model, pick[:5], {}, "1")  # warm-up
    res, t = run_setting(model, pick, {}, "1")
    rec = {"torch": torch.__version__, "simulations": len(pick), "ms_per_simulation": round(1000 * t / len(pick), 2),
           **compare_sims([res[k] for k in pick], [base[k] for k in pick])}
    print(json.dumps(rec, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(rec, indent=1) + "\n")


def layout(args) -> None:
    """The scorer's local layout (GLACIER_WORKERS=<N>x<T>) against its default in-process layout on the same seeded
    sample: every kept simulation compared bit for bit, and the wall time of each."""
    import os
    import torch
    from predict.scorers.glacier import _scorer as GS
    from predict.scorers.glacier import load
    mols = load_inputs(args.inputs)
    pick, _ = sample(args, mols)

    def scorer():
        sc = GS.GlacierScorer()
        sc.model, sc.device, sc.path, sc.disk_loaded = load(GS.LOCAL_CHECKPOINT, threads=4), "cpu", GS.LOCAL_CHECKPOINT, True
        sc.cache_dir = Path("/nonexistent/glacier_cache")  # no disk cache: flush() writes nothing
        return sc

    os.environ.pop(GS.WORKERS_ENV, None)
    serial = scorer()
    t0 = time.perf_counter()
    serial.simulate(pick, log=lambda m: None)
    t_serial = time.perf_counter() - t0
    os.environ[GS.WORKERS_ENV] = args.layout
    par = scorer()
    par.workers(GS.workers_layout(), log=lambda m: None)  # started before the clock: a run pays it once
    t0 = time.perf_counter()
    par.simulate(pick, log=lambda m: None)
    t_par = time.perf_counter() - t0
    par.close()
    os.environ.pop(GS.WORKERS_ENV, None)
    c = compare_sims([par.sims[k] for k in pick], [serial.sims[k] for k in pick])
    rec = {"torch": torch.__version__, "layout": args.layout, "simulations": len(pick), "serial_s": round(t_serial, 2),
           "layout_s": round(t_par, 2), "serial_ms_each": round(1000 * t_serial / len(pick), 2), "layout_ms_each": round(1000 * t_par / len(pick), 2), **c}
    print(json.dumps(rec, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(rec, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["plan", "split", "variants", "recheck", "layout"])
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--g", type=int, default=100)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--torch-profile", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--layout", default="8x2", help="layout: GLACIER_WORKERS for the parallel side")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    {"plan": plan, "split": split, "variants": variants, "recheck": recheck, "layout": layout}[args.cmd](args)


if __name__ == "__main__":
    main()
