"""Which torch thread counts reproduce the cached GLACIER simulations (made on the laptop at 4 threads) bit for bit."""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))

def main():
    import pyarrow.parquet as pq, torch
    from predict.scorers.glacier import ADDUCTS, load, simulate
    from predict.scorers.glacier._scorer import INSTRUMENT, LOCAL_CHECKPOINT, strongest
    parts = sorted((ROOT / "build/rankers/glacier/sim_cache").glob("part-*.parquet"))
    rng = np.random.default_rng(0); rows = []
    for p in rng.choice(parts, size=min(len(parts), 40), replace=False):
        t = pq.read_table(p).to_pydict()
        for i in rng.choice(len(t["smiles"]), size=min(len(t["smiles"]), 10), replace=False):
            if t["adduct"][i] in ADDUCTS:
                rows.append((t["smiles"][i], t["adduct"][i], t["energy"][i], t["mz"][i], t["intensity"][i]))
    out = {"simulations": len(rows), "torch": torch.__version__}
    for threads in (1, 2, 4, 8, 16, 32):
        model = load(LOCAL_CHECKPOINT, threads=threads); same = 0; t0 = time.perf_counter()
        for s, a, e, mz, it in rows:
            sim = simulate(model, [s], [float("nan") if e < 0 else e], a, INSTRUMENT, batch_size=1)[0]
            if sim is None or mz is None:
                same += sim is None and mz is None; continue
            x, c = strongest(sim.mz, sim.intensity), strongest(mz, it)
            same += np.array_equal(x[0], c[0]) and np.array_equal(x[1], c[1])
        out[f"threads_{threads}"] = {"identical": int(same), "ms_per_simulation": round(1000 * (time.perf_counter() - t0) / len(rows), 2)}
        print(threads, out[f"threads_{threads}"], flush=True)
    print(json.dumps(out))

if __name__ == "__main__":
    main()
