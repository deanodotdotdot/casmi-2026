"""The serving path of a variant on the placeholder (or a subset of it), the way the Kaggle kernel runs it, for timing
and for the list-for-list equality check of a speed change (results/rankers/perf/README.md).

  .venv/bin/python -I rankers/perf/serve.py data                            # hard-link the kernel's data files (once)
  .venv/bin/python -I rankers/perf/serve.py subset --n 40 --seed 0          # build/rankers/perf/subset_40.parquet
  PYTHON_CPU_COUNT=4 build/rankers/perf/venv/bin/python rankers/perf/serve.py run --label before_40 [--spectra build/rankers/perf/subset_40.parquet]
      [--method merge_rerank_combined3_regroup_top300_poolstruct] [--profile] [--dump-inputs]
  .venv/bin/python -I rankers/perf/serve.py compare build/rankers/perf/runs/A/submission.csv build/rankers/perf/runs/B/submission.csv

`run` calls predict.run.predict_merge with the kernel's arguments (deploy/notebook.py: --processes and --threads the CPU
count, the parameters file, the pool counts) on the kernel's data files, hard-linked from build/kaggle/dataset into
build/rankers/perf/data (read only), with an empty GLACIER simulation cache of its own (GLACIER_SIM_CACHE), as on Kaggle,
and no fragment cache. Outputs under build/rankers/perf/runs/<label>/: submission.csv, timing.json, log.txt and, with
--profile, the main process's cProfile (main.prof, main_top.txt); with --dump-inputs, the extra scorers' inputs (each
molecule's cleaned rows, its first TOP keys, their SMILES and tiers) as inputs.pkl, for profiling a scorer alone.
`run` needs Python 3.13 (the dry run's venv, build/rankers/perf/venv) started without -I or -E: PYTHON_CPU_COUNT is how it
takes the kernel's 4 CPUs, Python 3.12 (.venv) has no such variable and -I/-E make the interpreter ignore it, and either
way the run would take the laptop's 16 CPUs (16 torch threads) unnoticed; `run` refuses that (check_cpu_count).
`compare` compares two submissions list for list: identical lists, first guesses, and the lists that differ below rank 1.

`run --option` applies a speed option that is not part of the shipped code, for measuring what it does to the lists
(results/rankers/perf/README.md, the float-level options); the code under predict/ is untouched, the option patches it in
this process only:
  glacier_batch=N        GLACIER's simulations in batches of N per adduct (sorted by atom count, as simulate() sorts)
                         instead of one at a time
  glacier_procs=K        GLACIER's simulations on K spawned worker processes (one at a time in each) ...
  glacier_threads=T      ... of T torch threads each (default 1)
  sparse_embed           the tier-B structure embeddings' first layer as a weighted sum of the fingerprint's weight rows
                         (torch.nn.functional.embedding_bag) instead of the dense 4,096-wide product
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

PERF = ROOT / "build" / "rankers" / "perf"
DATA = PERF / "data"
RUNS = PERF / "runs"
P = "merge_rerank_combined3_regroup_top300_poolstruct"


KERNEL_FILES = ("library.parquet", "pool.parquet", "pool_A.parquet", "ranker.pt", "pool_A_embeddings.npy", "pool_A_embeddings_keys.parquet")


def data(args) -> None:
    """Hard-link the kernel's data files from build/kaggle/dataset into DATA (read only; nothing is copied) and copy the code
    dataset's pool_counts.parquet."""
    import shutil
    src = ROOT / "build" / "kaggle" / "dataset"
    DATA.mkdir(parents=True, exist_ok=True)
    for f in KERNEL_FILES:
        if not (DATA / f).exists():
            os.link(src / f, DATA / f)
    if not (DATA / "pool_counts.parquet").exists():
        shutil.copyfile(ROOT / "build" / "kaggle" / "code_dataset" / "pool_counts.parquet", DATA / "pool_counts.parquet")
    print(f"{DATA}: {sorted(p.name for p in DATA.iterdir())}")


def subset(args) -> None:
    import numpy as np
    import pyarrow.parquet as pq
    from predict import TEST_PARQUET
    t = pq.read_table(TEST_PARQUET)
    ids = list(dict.fromkeys(t.column("molecule_id").to_pylist()))
    pick = set(np.random.default_rng(args.seed).choice(ids, size=args.n, replace=False).tolist())
    mask = [m in pick for m in t.column("molecule_id").to_pylist()]
    import pyarrow as pa
    out = PERF / f"subset_{args.n}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t.filter(pa.array(mask)), out)
    print(f"{out}: {sum(mask)} spectra of {len(pick)} molecules")


_WORKER_MODEL = None


def _glacier_worker_init(path: str, threads: int) -> None:
    global _WORKER_MODEL
    from predict.scorers.glacier import load
    _WORKER_MODEL = load(path, threads=threads)


def _glacier_worker(chunk: list) -> list:
    from predict.scorers.glacier import _scorer as GS
    from predict.scorers.glacier import simulate
    out = []
    for s, a, e in chunk:
        sim = simulate(_WORKER_MODEL, [s], [float("nan") if e < 0 else e], a, GS.INSTRUMENT, batch_size=1)[0]
        out.append(None if sim is None else GS.strongest(sim.mz, sim.intensity))
    return out


def apply_options(options: list[str], log) -> dict:
    """Patch the speed options into this process (see the module docstring); returns them parsed."""
    opts = dict(o.split("=", 1) if "=" in o else (o, "1") for o in options)
    from collections import defaultdict
    if "glacier_batch" in opts or "glacier_procs" in opts:
        from predict.scorers.glacier import _scorer as GS
        batch = int(opts.get("glacier_batch", 1))
        procs, threads = int(opts.get("glacier_procs", 1)), int(opts.get("glacier_threads", 1))

        def simulate_option(self, pairs, log=print):
            from predict.scorers import find_input
            from predict.scorers.glacier import simulate
            todo = [p for p in dict.fromkeys(pairs) if p not in self.sims]
            if not todo:
                return
            t = time.time()
            if procs > 1:
                from multiprocessing import get_context
                path = str(find_input("glacier_msg.ckpt", local=GS.LOCAL_CHECKPOINT))
                chunks = [todo[i:i + 25] for i in range(0, len(todo), 25)]
                with get_context("spawn").Pool(procs, initializer=_glacier_worker_init, initargs=(path, threads)) as pool:
                    for part, res in zip(chunks, pool.imap(_glacier_worker, chunks)):
                        self.sims.update(zip(part, res))
            else:
                by = defaultdict(list)
                for k in todo:
                    by[(k[1], k[2])].append(k)
                for (a, e), ks in by.items():
                    sims = simulate(self.model, [k[0] for k in ks], [float("nan") if e < 0 else e] * len(ks), a, GS.INSTRUMENT, batch_size=batch,
                                    device=self.device)
                    for k, sim in zip(ks, sims):
                        self.sims[k] = None if sim is None else GS.strongest(sim.mz, sim.intensity)
            secs = time.time() - t
            self.timing["simulations"] += len(todo)
            self.timing["simulate_s"] += secs
            log(f"glacier (option {opts}): {len(todo):,} simulations in {secs:.1f} s ({1000 * secs / len(todo):.1f} ms each)")
        GS.GlacierScorer.simulate = simulate_option
    if "sparse_embed" in opts:
        import predict.ranker as PR

        def embed_sparse(self, fps, keys):
            import numpy as np
            import torch
            import torch.nn.functional as F
            net = self.model.structure_encoder.net
            lin1, act, lin2 = net[0], net[1], net[3]
            keys = list(keys)
            pos = np.array([fps.index[k] for k in keys], np.int64)
            out = []
            with torch.no_grad():
                for i in range(0, len(pos), 4096):
                    p = pos[i:i + 4096]
                    starts, ends = fps.offsets[p], fps.offsets[p + 1]
                    lengths = ends - starts
                    src = np.repeat(starts - np.r_[0, np.cumsum(lengths)[:-1]], lengths) + np.arange(lengths.sum())
                    idx = torch.from_numpy(fps.idx[src].astype(np.int64))
                    w = torch.from_numpy(np.log1p(fps.cnt[src].astype(np.float32)))
                    off = torch.from_numpy(np.r_[0, np.cumsum(lengths)[:-1]].astype(np.int64))
                    if not hasattr(self, "_w1t"):
                        self._w1t = lin1.weight.t().contiguous()  # (4096, 2048): one row per fingerprint bit
                    h = F.embedding_bag(idx, self._w1t, off, mode="sum", per_sample_weights=w) + lin1.bias
                    out.append(F.normalize(lin2(act(h)).float(), dim=-1).numpy())
            v = np.concatenate(out) if out else np.zeros((0, lin2.out_features), np.float32)
            return v.astype(np.float16).astype(np.float32)
        PR.RankerScorer.embed_fingerprints = embed_sparse
    if opts:
        log(f"options: {opts}")
    return opts


def check_cpu_count() -> None:
    """Refuse a run whose CPU count is not the PYTHON_CPU_COUNT it was given (Python before 3.13 has no such variable, and
    -I or -E make the interpreter ignore it): the run would silently take every CPU of the machine instead of the kernel's."""
    want = os.environ.get("PYTHON_CPU_COUNT")
    if want and os.cpu_count() != int(want):
        raise SystemExit(f"PYTHON_CPU_COUNT={want} but os.cpu_count() is {os.cpu_count()} (Python {sys.version.split()[0]}, "
                         f"ignore_environment={bool(sys.flags.ignore_environment)}): run serve.py with build/rankers/perf/venv/bin/python "
                         "(Python 3.13) and without -I or -E")


def run(args) -> None:
    check_cpu_count()
    out = RUNS / args.label
    out.mkdir(parents=True, exist_ok=True)
    sim_cache = out / "sim_cache"  # empty: every simulation is computed, as on Kaggle
    if sim_cache.exists():
        import shutil
        shutil.rmtree(sim_cache)
    os.environ["GLACIER_SIM_CACHE"] = str(sim_cache)
    logf = open(out / "log.txt", "w")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    from predict.run import predict_merge
    apply_options(args.option, log)
    if args.dump_inputs:
        import predict.rerank as rr
        original = rr.Reranker.extra_features

        def dumping(self, side, tops, mats, rows_of, ctx):
            import pandas as pd
            tb = rr.FEATURES.index("tier_b")
            dump = [{"molecule_id": mid, "rows": rows_of.get(mid, pd.DataFrame()), "keys": list(keys), "smiles": [side.smiles_of(k) for k in keys],
                     "tier_b": mats[mid][:, tb].copy()} for mid, keys in tops.items()]
            with open(out / "inputs.pkl", "wb") as f:
                pickle.dump({"method": args.method, "spectra": str(args.spectra), "molecules": dump}, f)
            return original(self, side, tops, mats, rows_of, ctx)
        rr.Reranker.extra_features = dumping
    cpus = os.cpu_count() or 1
    processes = args.processes or cpus  # the kernel: both the CPU count; locally --processes may be raised (per-item workers, ordered results)
    kw = dict(checkpoint=DATA / "ranker.pt", pool_embeddings=DATA / "pool_A_embeddings", merge_params=args.merge_params, pool_cache_dir=DATA,
              processes=processes, threads=cpus, pool_counts=DATA / "pool_counts.parquet")
    log(f"{args.method} on {args.spectra}: {cpus} cpus ({processes} processes, {cpus} torch threads), GLACIER_SIM_CACHE {sim_cache}, "
        f"GLACIER_WORKERS {os.environ.get('GLACIER_WORKERS') or 'unset'}")
    t0 = time.time()
    if args.profile:
        import cProfile
        import pstats
        prof = cProfile.Profile()
        prof.enable()
    record = predict_merge(args.spectra, DATA / "library.parquet", DATA / "pool.parquet", args.method, out / "submission.csv", False,
                           out / "timing.json", log, **kw)
    if args.profile:
        prof.disable()
        prof.dump_stats(out / "main.prof")
        with open(out / "main_top.txt", "w") as f:
            pstats.Stats(prof, stream=f).sort_stats("cumulative").print_stats(80)
            pstats.Stats(prof, stream=f).sort_stats("tottime").print_stats(60)
    log(f"done in {time.time() - t0:.1f} s; total_s {record['total_s']}")


def compare(args) -> None:
    import pandas as pd
    a = pd.read_csv(args.a, dtype=str).set_index("molecule_id")["smiles"]
    b = pd.read_csv(args.b, dtype=str).set_index("molecule_id")["smiles"]
    ids = sorted(set(a.index) | set(b.index))
    same = first = 0
    diff_order = diff_set = 0
    differing = []
    for m in ids:
        la, lb = (a.get(m) or "").split(";"), (b.get(m) or "").split(";")
        same += la == lb
        first += la[:1] == lb[:1]
        if la != lb:
            differing.append(m)
            if set(la) == set(lb):
                diff_order += 1
            else:
                diff_set += 1
    rec = {"a": str(args.a), "b": str(args.b), "molecules": len(ids), "identical_lists": same, "same_first_guess": first,
           "differing_lists": len(differing), "differing_only_in_order": diff_order, "differing_in_members": diff_set}
    try:  # the placeholder's MRR of each (deploy.kaggle.score_placeholder: the recovered answer key)
        from deploy.kaggle import score_placeholder
        rec["placeholder_a"], rec["placeholder_b"] = (
            {k: round(float(v), 5) if isinstance(v, float) else v for k, v in (score_placeholder(Path(x)) or {}).items()} for x in (args.a, args.b))
    except Exception as e:  # noqa: BLE001
        rec["placeholder_error"] = repr(e)
    rec["differing_ids"] = differing
    print(json.dumps({k: v for k, v in rec.items() if k != "differing_ids"}, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(rec, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data")
    s = sub.add_parser("subset")
    s.add_argument("--n", type=int, default=40)
    s.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("run")
    r.add_argument("--label", required=True)
    r.add_argument("--spectra", default=str(ROOT / "data" / "competition" / "test.parquet"))
    r.add_argument("--method", default=P)
    r.add_argument("--merge-params", default=None)
    r.add_argument("--profile", action="store_true")
    r.add_argument("--dump-inputs", action="store_true")
    r.add_argument("--processes", type=int, default=None, help="worker processes (default: the CPU count, as the kernel); torch threads stay the CPU count")
    r.add_argument("--option", action="append", default=[], help="a speed option (module docstring), e.g. glacier_batch=32")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--out", default=None)
    args = ap.parse_args()
    {"data": data, "subset": subset, "run": run, "compare": compare}[args.cmd](args)


if __name__ == "__main__":
    main()
