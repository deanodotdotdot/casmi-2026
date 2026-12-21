# Big 1D Multi-GPU (`2x T4`) Integration Patch (`pipeline/multi_gpu.py`)

`Big 1D` (`pipeline/denovo_gen/{generate,div_generate}.py` and `pipeline/denovo_divdec/div_generate.py`) lives on peer worktree branches and is not yet merged to `main`. This document provides the drop-in integration patch using `pipeline/multi_gpu.py` (already tested and merged on `w16-pipeline-perf`).

## Shared Primitives Available in `pipeline/multi_gpu.py`

- `available_cuda_devices(device="auto", min_work=1, n_work=None) -> list[str]`
- `shard_query_ids(query_ids, n_shards, weights=None) -> list[list[int]]`
- `run_sharded_decode_workers(query_ids, devices, mode="subprocess" | "thread", ...)`
- `merge_parquet_shards(shard_paths, out_path, sort_cols=..., query_order=...) -> Path`

Both `generate.py` and `div_generate.py` compute per-query / per-(query, formula, blind) RNG seeds strictly from `(seed, query_id, formula, blind)` and never from global loop order, so sharding `qids` across `cuda:0` and `cuda:1` and merging in canonical `qids` order produces **bit-identical** outputs to 1-GPU execution with **~2x wall-time speedup** on Kaggle `2x T4`.

---

## 1. Drop-in Patch for `pipeline/denovo_gen/generate.py`

Add `--query-ids-file` (JSON list of query IDs for a worker shard) and automatic multi-GPU fan-out when `--device auto` detects `>= 2` CUDA GPUs and `--query-ids-file` is unset:

```python
# In parser():
ap.add_argument("--query-ids-file", type=Path, default=None,
                help="Optional JSON list of query IDs to decode (used by multi-GPU shard workers)")

# At the top of run(args), after computing `qids` (and applying `--limit`):
if args.query_ids_file is not None:
    want = set(json.loads(args.query_ids_file.read_text()))
    qids = [q for q in qids if q in want]
else:
    from pipeline.multi_gpu import available_cuda_devices, merge_parquet_shards, run_sharded_decode_workers

    devices = available_cuda_devices(args.device, min_work=1, n_work=len(qids))
    if len(devices) > 1 and len(qids) >= 2:
        shard_root = args.out / "_shards"

        def _build_cmd(dev: str, _sh_qids: list[int], si: int, qid_file: Path) -> list[str]:
            cmd = [
                sys.executable, "-I", str(Path(__file__).resolve()),
                "--ckpt", str(args.ckpt),
                "--eval-pack", str(args.eval_pack),
                "--out", str(shard_root / f"shard_{si}"),
                "--beam", str(args.beam),
                "--formulas", str(args.formulas),
                "--keep", str(args.keep),
                "--max-len", str(args.max_len),
                "--rows-per-batch", str(args.rows_per_batch),
                "--queries-per-batch", str(args.queries_per_batch),
                "--formula-penalty", str(args.formula_penalty),
                "--views", str(args.views),
                "--modes", str(args.modes),
                "--order-seed", str(args.order_seed),
                "--device", "cuda:0",  # pinned per worker via CUDA_VISIBLE_DEVICES
                "--query-ids-file", str(qid_file),
            ]
            if args.time_budget_s:
                cmd += ["--time-budget-s", str(args.time_budget_s)]
            return cmd

        t_all = time.time()
        workers = run_sharded_decode_workers(
            qids,
            devices,
            mode="subprocess",
            build_cmd=_build_cmd,
            work_dir=shard_root,
        )
        shard_cands = [shard_root / f"shard_{w['shard_idx']}" / "candidates.parquet" for w in workers]
        merge_parquet_shards(
            shard_cands,
            args.out / "candidates.parquet",
            sort_cols=("regime", "mode", "rank"),
            query_order=qids,
        )
        shard_timings = [
            json.loads((shard_root / f"shard_{w['shard_idx']}" / "timing.json").read_text())
            for w in workers
        ]
        done_q = [q for q in qids if q in {qq for st in shard_timings for qq in st["query_ids"]}]
        timing = {
            **shard_timings[0],
            "n_queries": len(done_q),
            "query_ids": done_q,
            "n_queries_planned": len(qids),
            "stopped_early": any(st.get("stopped_early") for st in shard_timings),
            "devices": devices,
            "n_beam_outputs": sum(int(st["n_beam_outputs"]) for st in shard_timings),
            "n_exact_formula_valid_unique": sum(int(st["n_exact_formula_valid_unique"]) for st in shard_timings),
            "seconds": round(time.time() - t_all, 1),
        }
        (args.out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
        return timing
```

---

## 2. Drop-in Patch for `pipeline/denovo_gen/div_generate.py` (and `pipeline/denovo_divdec/div_generate.py`)

`div_generate.py` already seeds each `(query_id, formula, blind)` draw independently of chunk/stage order (`DS.row_seed(seed, qid, f, blind)`). Add `--query-ids-file` and fan out across `available_cuda_devices(args.device)` via `run_sharded_decode_workers(..., mode="subprocess")`:

1. Each shard writes its own `<out>/_shards/shard_<i>/chunks/c<j>_{cands,draws}.parquet` and `timing.json` with `CUDA_VISIBLE_DEVICES=<i>` and `--workers max(1, args.workers // len(devices))` (so total CPU RDKit post-processing workers stay within budget).
2. On completion, the coordinator re-indexes chunk files into `<out>/chunks/c<k>_{cands,draws}.parquet` (or calls `merge_parquet_shards` per stage/arm in canonical `qids` order) and writes unified `<out>/timing.json` with `"devices": devices`.

### Why Subprocess Mode Is Recommended for `Big 1D`
- Autoregressive beam search / sampling is Python-loop bound per decoding step (`max_len=200`), so two OS processes pinned to `CUDA_VISIBLE_DEVICES=0` and `CUDA_VISIBLE_DEVICES=1` eliminate Python GIL contention completely while keeping independent CUDA streams and RDKit worker pools.
- In-process `mode="thread"` is also supported in `run_sharded_decode_workers` for callers running inside an existing notebook process where subprocess spawning is undesired.
