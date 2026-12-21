# Stage 2 Mandatory 1,000-Spectrum Breakpoint-Labelling Pilot

- **Date:** 2026-11-23
- **Branch:** `exp/simulator-timstof`
- **Script:** [`stage2_label.py`](scripts/stage2_label.py)
- **Pilot record:** `build/simulator_timstof/stage2/pilot/pilot_summary.json` (1,000 stratified spectra strictly from `split in {"train", "val"}`, zero Gate leakage)
- **Full label build:** `build/simulator_timstof/stage2/labels/labels.parquet` (`688,625` spectra across `205,348` unique molecules, `0` overflows, `32.88 MB`, built in `98.5 s` on 24 CPU cores)

## 1. Exact Depth-<=3 Breakpoint Enumeration Speed and Disk Footprint

GLACIER's fragment decoder predicts 200 breakpoint sets of cardinality $k \in \{0, 1, 2, 3\}$ (`MAX_TREE_DEPTH = 3`), and `breakpoints_to_patterns` takes the distinct connected components of size $\ge 2$ after deleting each breakpoint set's atoms. A connected subgraph $C$ ($|C| \ge 2$) is reachable at depth $\le 3$ if and only if its external boundary satisfies $|N(C)| \le 3$, in which case $S = N(C)$ is its unique minimal breakpoint set. Using Numba 2×`uint64` bitmask BFS with exact nested component pruning (`stage2_label.py`, verified bit-identical against `_dag.unique_rows` with zero duplicates on cyclic, bridged, and flavonoid test molecules):

- **1,000-spectrum pilot (556 unique molecules, 12 CPU cores):** `1.04 s` wall (`1.04 ms/spectrum`; per-molecule enumeration mean `1.50 ms`, p90 `2.30 ms`, max `18.14 ms`; `0` overflows).
- **Compressed label disk footprint:** `30.8 bytes/spectrum` (`30.8 KB` for 1,000 spectra; **`32.88 MB`** for all `688,625` train + val spectra in `spectra.parquet`).
- **Conclusion on cost:** Full train + val labelling runs locally on CPU in under two minutes and needs no cloud scratch disk.

## 2. Reachable Stage 2 Headroom Over Frozen GLACIER (`+H2O/+2H2O`)

Every pilot spectrum is evaluated on the exact `term_peaks` fragment view comparing published GLACIER's frozen 200 predicted breakpoint slots (`frz_w`, including Arm 2/3's `-H2O`/`-2H2O` shifts) against exhaustive depth-<=3 MAGMa fragments (`d3_w`) and the top-200-slot breakpoint oracle (`sel200`):

| Stratum (`split in {train, val}`) | Spectra | Med atoms | Med frag peaks | Med BP targets (p90) | Frozen `+H2O` cov (10 mDa) | Depth-<=3 `+H2O` cov (10 mDa) | Gain (10 mDa) | Gain (tight 4 mDa) | Frozen `+H2O` cosine ceiling | Depth-<=3 `+H2O` cosine ceiling | Top-200 oracle ceiling | Ceiling gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cho_small` (`nat <= 30`) | 250 | 23 | 20 | 9 (22) | 0.6735 | 0.7191 | +0.0457 | +0.0322 | 0.7530 | 0.7920 | 0.7916 | **+0.0390** |
| `cho_large` (`nat > 30`) | 250 | 43 | 4 | 3 (22) | 0.5179 | 0.6664 | **+0.1485** | **+0.0923** | 0.5887 | 0.7217 | 0.7205 | **+0.1330** |
| `enveda180_timstof` | 300 | 23 | 26 | 19 (34) | 0.9628 | 0.9871 | +0.0243 | +0.0322 | 0.9792 | 0.9915 | 0.9911 | +0.0124 |
| `other_public` | 200 | 23 | 11 | 9 (27) | 0.8387 | 0.8874 | +0.0487 | +0.0441 | 0.8721 | 0.9098 | 0.9095 | **+0.0377** |

## 3. Pilot Findings and Go Decision for Stage 2

1. **Large C,H,O natural products (`nat > 30`, median 43 heavy atoms) have major reachable Stage 2 headroom:** frozen GLACIER's 200 slots cover only `51.8%` of fragment intensity (`0.5887` cosine ceiling), whereas depth-<=3 breakpoints with `-H2O`/`-2H2O` reach `66.6%` (**`+14.85` pp**, and **`+9.23` pp** even at tight `4 mDa` tolerance) and raise the cosine ceiling by **`+0.1330`** (`0.5887 -> 0.7217`). Nearly `100%` of that headroom (`0.7205`) fits inside GLACIER's 200 slots.
2. **Smaller C,H,O (`+0.0390` ceiling) and other public spectra (`+0.0377` ceiling) also gain cleanly**, including at `4 mDa` tolerance (`+3.22` pp and `+4.41` pp).
3. **timsTOF (`enveda-180`) label sanity check (`simulator-timstof.md` §9):** timsTOF spectra indeed have more peaks (median `59` full / `26` fragment peaks vs. `15.5` / `11` on public libraries) and need ~2× as many breakpoint targets per spectrum (median `19`, p90 `34` vs. median `9`, p90 `27` on public libraries), which still sits comfortably inside GLACIER's 200 slots.
4. **Go decision:** Proceed to Stage 2 joint fragment-decoder and peak-height fine-tuning starting from converged Stage 1 checkpoints (**Arm 3** for best accuracy and **Arm 2** for baseline CPU speed), scaling `frag_logits` by GLACIER's native `linsat_tau = 15.0`, matching target breakpoints via Hungarian assignment across all 4 decoder layers, and anchoring all unmatched slots to the frozen Stage 1 teacher so existing 200-slot recall cannot collapse.
