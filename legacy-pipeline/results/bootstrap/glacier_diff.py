import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
def main():
    import pyarrow.parquet as pq
    from predict.scorers.glacier import ADDUCTS, load, simulate
    from predict.scorers.glacier._scorer import INSTRUMENT, LOCAL_CHECKPOINT, strongest
    parts = sorted((ROOT / "build/rankers/glacier/sim_cache").glob("part-*.parquet"))
    rng = np.random.default_rng(1); rows = []
    for p in rng.choice(parts, size=20, replace=False):
        t = pq.read_table(p).to_pydict()
        for i in rng.choice(len(t["smiles"]), size=min(len(t["smiles"]), 8), replace=False):
            if t["adduct"][i] in ADDUCTS: rows.append((t["smiles"][i], t["adduct"][i], t["energy"][i], t["mz"][i], t["intensity"][i]))
    res = {}
    for th in (1, 4, 8):
        m = load(LOCAL_CHECKPOINT, threads=th)
        res[th] = [simulate(m, [s], [float("nan") if e < 0 else e], a, INSTRUMENT, batch_size=1)[0] for s, a, e, _, _ in rows]
    def cmp(xs, ys):
        same_peaks = same_bits = 0; worst = 0.0
        for x, y in zip(xs, ys):
            if x is None or y is None: same_peaks += x is None and y is None; same_bits += x is None and y is None; continue
            if np.array_equal(x[0], y[0]):
                same_peaks += 1
                same_bits += np.array_equal(x[1], y[1])
                worst = max(worst, float(np.max(np.abs(x[1] - y[1]) / np.maximum(np.abs(y[1]), 1e-300))))
        return dict(n=len(xs), same_peak_mz=same_peaks, bit_identical=same_bits, max_rel_intensity_diff=worst)
    cache = [strongest(mz, it) if mz is not None else None for _, _, _, mz, it in rows]
    S = {th: [strongest(s.mz, s.intensity) if s is not None else None for s in res[th]] for th in res}
    print("remote 4 threads vs laptop cache:", cmp(S[4], cache))
    print("remote 1 thread  vs remote 4    :", cmp(S[1], S[4]))
    print("remote 8 threads vs remote 4    :", cmp(S[8], S[4]))
if __name__ == "__main__":
    main()
