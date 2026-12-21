# Google Colab Parallelization, Sharding, and Reliability Guide (`simulator-timstof`)

This note records the user's preferences and our verified engineering practices for running GPU workloads in [`scripts/colab_ops.py`](scripts/colab_ops.py), [`scripts/simulate_gpu.py`](scripts/simulate_gpu.py), and [`scripts/stage2_train.py`](scripts/stage2_train.py).

## 1. Parallelization Policy

- **Optimize for wall-clock time, not compute-unit thrift, whenever the workload genuinely benefits from parallelism.** Parallelize as aggressively as the workload and Colab's live GPU pool support, without adding needless coordination overhead or duplicated work.
- **When to parallelize across VMs:**
  - **Independent training arms** (e.g., Stage 2 `s2_arm3` and `s2_arm2` running concurrently on separate VMs).
  - **Embarrassingly parallel simulation / Gate evaluation** (`1.81M` deduplicated spectra): partition cleanly with zero work duplication (`eval-sharded`).
- **When NOT to parallelize needlessly:**
  - **Single training runs:** keep each model on one GPU with vectorized batching and TF32 (`~5–6 steps/sec` on L4) rather than multi-node gradient sync over Colab proxy sockets.
  - **Fast local CPU steps** (`stage2_label.py` labels all `688,625` spectra in `98 s` on 24 local CPU cores; `merge-shards` and `evaluate_gate.py` take seconds locally).

## 2. Two-Level Parallelism for Gate Evaluation (`eval-sharded`)

1. **Zero-overlap formula-partitioned VM sharding (`--num-shards K --max-parallel K`):**
   - `assign_molecule_shards()` in [`simulate_gpu.py`](scripts/simulate_gpu.py) bin-packs Gate molecules by `glacier_formula` (since all rivals of a molecule share its molecular formula). Across `K = 3` shards this gives `[603,194, 603,194, 603,193]` simulations (**`0.01%` duplication overhead**).
   - Each shard runs simulation AND scoring independently on its own Colab VM and downloads only compact score parquets (~10 MB), then local `simulate_gpu.py merge-shards` verifies identical `checkpoint_sha256` + disjoint `gate_mol_id` coverage and assembles bit-identical Gate outputs.
   - Shards are **individually resumable**: rerunning `eval-sharded` skips any shard whose local `sim_record.json` already matches the checkpoint SHA-256.
2. **Intra-GPU multi-process workers (`--gpu-procs 2`):**
   - Because GLACIER uses `< 1 GB` VRAM per process while `_dag.unique_rows` and `merge_rows` run on CPU, running `2` non-daemonic `spawn` CUDA processes (`ctx.Process(daemon=False)` so each can spawn its own `DataLoader` workers) overlaps CPU post-processing with CUDA kernels.
   - Measured speedup on L4 (`s2_arm3`): **`536–545 sims/sec` per L4** (`1.67 GB` peak VRAM) vs. `334 sims/sec` single-process (**`1.6×` faster per GPU**; combined with multi-VM sharding, a full `1.81M`-simulation Gate run drops from `~95 min` to `~20–35 min`).

## 3. Accelerator Selection and Colab Concurrency Behavior

- **Preferred GPU order:** `--gpu L4 --fallback-gpu A100,T4` (not `A100` first unless `A100` is confirmed available). In practice on this account, `A100` frequently returns `503 Service Unavailable` (spending ~3 minutes per retry before falling back), whereas `L4` allocates much more reliably and runs at `~5–6 steps/sec` (Stage 2 training) and `~540 sims/sec` (Gate eval with `--gpu-procs 2`).
- **Concurrent GPU allocations:** Google Colab does not publish a fixed concurrent-GPU limit; capacity is allocated dynamically by pool load and compute-unit balance.
  - **Empirically verified on this account (23 Nov 2026):** **5 simultaneous GPUs (`3× L4 + 2× T4`)** allocated and ran concurrently (`8.12 CU/hr`). Requesting a 4th concurrent `L4` hit `Allocation refused (precondition failed)` (observed `L4` concurrent ceiling = `3`), and `--fallback-gpu T4` immediately allocated `2` additional `T4` GPUs in parallel.
  - **Measured Gate evaluation speeds with `--gpu-procs 2` (non-TF32 fp32):**
    - `A100` (83 GB RAM, 12 vCPUs): **`~720 sims/sec`** (`s2_arm2`, `~10.5 min` per 452k-sim shard).
    - `L4` (53 GB RAM, 12 vCPUs): **`536–552 sims/sec`** (`s2_arm3`, 2 encoders; `~18 min` per 603k-sim shard) and **`571 sims/sec`** (`s2_arm2`, 1 encoder; `~13 min` per 452k-sim shard).
    - `T4` (12.7 GB RAM, 2 vCPUs): **`148–185 sims/sec`** (`~3.6×` slower than `L4`), and **2 GPU procs × 4 DataLoader workers OOM-kills T4's 12.7 GB host RAM** near shard completion! `simulate_gpu.py` now inspects `/proc/meminfo` and automatically clamps `gpu_procs=1, workers<=2` whenever host RAM `< 24 GiB`.
  - **Optimal sharding rule for `eval-sharded`:** `--num-shards 3 --max-parallel 3 --gpu L4 --fallback-gpu A100,T4 --gpu-procs 2` finishes a full `1.81M`-simulation Gate run in **~18–20 minutes** across 3 simultaneous `L4`s without spilling onto slower, low-RAM `T4`s (or use `--num-shards 4` when `A100` + `L4` slots are available).
  - Always pass a distinct session name (`-s <name>`) and an isolated `--config build/simulator_timstof/colab/sessions_<name>.json` per worker (`session_config()` in [`colab_ops.py`](scripts/colab_ops.py)) so concurrent processes never race on `sessions.json`.
- **Single-VM hot-patching (`--reuse-session`):** When tuning code mid-run on live VMs, `--reuse-session --resume-local` uploads only the `~80 KB` code bundle, restarts the detached process from the latest remote step, and avoids losing allocated L4s or re-uploading the `417 MB` training table.

## 4. Reliability and Monitoring Standards

Every long-running Colab workload must obey these guards (implemented in [`colab_ops.py`](scripts/colab_ops.py)):

1. **Detached remote execution (`run_remote_bg`):** Never run jobs lasting > 30 minutes over a foreground `colab exec` stream; Colab's proxy rotates WebSockets around 60 minutes. Run detached and poll every `45 s` with `exec_with_retry`.
2. **Non-blocking timeouts + GPU heartbeats:** Streaming commands use `select.select` to enforce both wall-clock and idle timeouts; `run_remote_bg` logs `nvidia-smi` utilization/VRAM when silent > `90 s` and aborts stalls after `600 s` idle (`max_idle_seconds = 600`).
3. **Frequent atomic checkpoint syncs + auto-recovery:** Training syncs `best.pt`, `best_overall.pt`, `last.pt`, `train_state.pt`, and `log.jsonl` atomically (`.tmp` + SHA-256 verification + rename) every `5,000` steps (~15–20 min on L4). On VM drop/preemption, `finally:` stops the broken session and an outer retry loop (`--max-vm-retries 2`) allocates a fresh VM and resumes automatically.
4. **Clean teardown:** Always call `colab stop -s <name>` with the session's own `--config` inside `finally:`, and verify `colab sessions` shows `0` active assignments when all jobs finish.
5. **Training vs. evaluation TF32 rule:** Keep TF32 **enabled** during GPU training (`allow_tf32 = True`, `~1.8×` faster fp32 matmuls) and **disabled** during Gate simulation (`allow_tf32 = False` in `simulate_gpu.py`) for exact `0.99995+` GPU-CPU parity.
