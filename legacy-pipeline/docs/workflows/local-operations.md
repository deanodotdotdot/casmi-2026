# Operations: machines, memory and downloads

Reference facts about the machines (revised 5 November 2026). The rules are in
[POLICY.md](../../POLICY.md#where-work-runs); nothing here is a cap or a check to run.

## Machines

| Machine | What it is | Use it for |
|---|---|---|
| The remote box (`ssh -i ~/.ssh/hetzner_swarm dean@157.180.1.37`, checkout `~/mass-spec`) | Ubuntu 24.04, 32 cores, 124 GB RAM, no GPU, no sudo; Modal and Kaggle CLIs authenticated | Default for all CPU work. Setup and its verified run: [cloud bootstrap](cloud_bootstrap.md). |
| Modal (`ranker/modal_app.py`, volume `mass-spec-ranker-data`) | A100 GPUs | Ranker training. |
| Kaggle | 4 CPUs, 30 GB, 9 hours, no internet | Submission inference only ([deploy](../../deploy/README.md)). |

The remote box is shared with another user's long-running jobs, which run their heaviest processes at nice 19,
so jobs at normal priority take precedence. Long jobs belong in `tmux` so that they survive a dropped SSH connection.

The laptop (an Apple M4 Max, 16 cores, 48 GB) is retired. It was the workplace until 5 November 2026, so the perf and
stage timings recorded before then, and every "laptop" in older records, refer to it.

## Memory

- **The serving path is a 12 to 25 GB job.** `predict/run.py` holds the 2.2 million-spectrum library and its
  indexes at about 12 GB; on the placeholder the windows stage reaches 20 GB and the fragment workers push past
  23 GB. The table builds (`benchmark/rerank_features.py`) and the skew check (3.8 million-row tables; 22.8 GB peak,
  `results/rankers/perf/README.md`) are the same size. Kaggle's 30 GB kernels pass it.
- **The library is shared.** `predict.search.Library` memory-maps its numeric arrays (peaks, the fine-bin matrix,
  2.6 GB on disk) from `~/.cache/mass-spec/library/<key>/`, built on first load and keyed by the table's path, size and
  modification time, so concurrent jobs share one copy through the page cache. `MASS_SPEC_LIBRARY_CACHE=off`
  disables it; it is always off on Kaggle.
- **The staged champion comparison** peaked at 10.2 GB of process-tree RSS cold ([pipeline timings](pipeline-timings.md)).
- **The spawn guard.** Multiprocessing with the spawn start method re-imports the launching script in every worker.
  A scratch script without an `if __name__ == "__main__":` guard that loaded the library at import time loaded it
  once per worker: 55 GB, which crashed the laptop on 3 November 2026. The rule is in POLICY.md.

## The cost of speculative runs

On 3 November 2026 a plan included two stacked runs (about an hour each at 12 threads and 12 GB) while a pending
Kaggle verdict would choose the recipe before either was needed. This is why POLICY.md asks for one candidate per
read and a fallback only when its condition occurs.

## Downloads

`scripts/download_raw.py` fetches every source with aria2c when it is on the `PATH`, else with curl, and verifies
the provider checksum; run it with `--only <name>` even for bytes fetched by hand, so that it writes the provenance.

- **Raw sources on the remote:** only `competition` and `coconut` are there; fetch any other with
  `scripts/download_raw.py --only <name>`. The remote has no aria2c and no sudo, so the script uses curl.
- **Zenodo** serves one connection at a few to tens of kB/s but allows parallel range requests, so aria2c with eight
  connections turns hours into minutes. Its file URL is `https://zenodo.org/api/records/<record>/files/<name>/content`.
- **NCBI's FTP** caps a client at about 2.3 MB/s in total; parallel connections gain nothing there.
- **Do not resume a partial file with `curl -C -`.** On 27 October 2026 a resumed NCBI download came back half again as
  large as the published file and failed its md5. aria2c's `-c` resumes from its control file and checks the md5
  itself:

  ```sh
  aria2c -x 8 -s 8 -k 1M -c --file-allocation=none --auto-file-renaming=false --allow-overwrite=true \
         --checksum=md5=<provider md5> -d <directory> -o <filename> <url>
  ```

New sources also need their inventory row and a layout note in `data/README.md`.
