"""#14a (exp-w5-timstof-ssl): how much can a new ranker B move the locked stack at most? CPU only, 0 compute units;
reads no CASMI file. A ceiling, read before any GPU run and before any new model exists.

The new encoder enters the stack only as a replacement of the cube's column `cos_B_ema` (one of the four columns of the
shipped `zscore_mean` ranker term, which is one of the four channels of the locked combiner_v2). So its effect on the
stack is bounded by what a B that knows the answer could do. Three label-using oracle channels, on the development
molecules (folds 0 to 4; `external_check` keeps the cube's values):
  * `oracle_b_first`:  B puts the answer first by the smallest margin: the answer's cos_B_ema becomes
                       max(its own, the best other candidate's + 1e-4);
  * `oracle_b_sd`:     B puts the answer first by one within-molecule standard deviation of cos_B_ema (a confident B);
  * `oracle_all4_first`: all four ranker columns put the answer first by the smallest margin (the whole ranker term,
                       for reference).
Each is read with judge.py cube (tier dev04, baseline and preset wave_d_s4_t1a, modes noref twins nolib, --no-log: an
oracle is not a candidate change and stays out of the swarm's ledger), with a control channel equal to the cube's own
columns that must read exactly 0.

Nothing is tuned on this output. It tells whether the decision rule's gate (np_cho at least +0.020 with locked weights)
can be reached by a change of ranker B alone.

Usage (from the worktree root; at most 4 CPU threads):
  nice -n 10 .venv/bin/python -I pipeline/results/track3_timstof_ssl/phase1_headroom.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.paths import DEV04_CUBE, OUT  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_timstof_ssl_cube as EV  # noqa: E402

EXP = "track3_timstof_ssl"
WORK = OUT / EXP / "headroom"
RECORD = HERE / "phase1_headroom.json"
MARGIN = 1e-4
READ = ("np_0_4", "np_cho", "np_chno", "enveda_0_4", "timsbench", "dev_pubchem_only")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def oracle_column(col: np.ndarray, is_answer: np.ndarray, group: np.ndarray, dev: np.ndarray, *, sd_margin: bool) -> np.ndarray:
    """The answer's value raised to the best other candidate's plus a margin (1e-4, or one within-molecule standard
    deviation), on development molecules; every other value unchanged."""
    col = np.asarray(col, np.float64)
    out = col.copy()
    df = pd.DataFrame({"g": group, "v": np.where(np.isfinite(col), col, np.nan), "a": is_answer})
    other_max = df.assign(v=np.where(df.a, np.nan, df.v)).groupby("g").v.transform("max").to_numpy()
    sd = df.groupby("g").v.transform(lambda x: x.std(ddof=1)).to_numpy()
    margin = np.where(np.isfinite(sd), sd, 0.0) if sd_margin else MARGIN
    want = other_max + margin
    hit = is_answer & dev & np.isfinite(col) & np.isfinite(want)
    out[hit] = np.maximum(col[hit], want[hit])
    return out


def own_rr(col: np.ndarray, is_answer: np.ndarray, group: np.ndarray, cut: int = 25) -> pd.Series:
    """Per molecule: the reciprocal rank of the answer in this column alone (ties counted against the answer; a place
    past `cut` or a missing value reads 0), the ranker's own MRR@25 over the cube's candidate rows."""
    v = np.where(np.isfinite(col), col, -np.inf)
    df = pd.DataFrame({"g": group, "v": v, "a": is_answer})
    av = df[df.a].groupby("g").v.max()
    df["av"] = df.g.map(av)
    place = df[~df.a & (df.v >= df.av)].groupby("g").size().reindex(av.index, fill_value=0) + 1
    rr = np.where(np.isfinite(av.to_numpy()) & (place.to_numpy() <= cut), 1.0 / place.to_numpy(), 0.0)
    return pd.Series(rr, index=av.index)


def own_readings(chans: dict[str, pd.DataFrame], ans: np.ndarray, group: np.ndarray, mols_t: pd.DataFrame) -> dict[str, Any]:
    """The ranker's own MRR@25 of cos_B_ema and of the shipped zscore_mean of the four columns, per slice, for the
    cube's values and each oracle: the conversion from a ranker-only gain to the stack's gain."""
    from pipeline.evaluation.judge import build_slice_masks
    masks = build_slice_masks(mols_t, tier="dev04")
    mkey = (mols_t.dataset.astype(str) + "::" + mols_t.molecule_id.astype(str)).to_numpy()
    out: dict[str, Any] = {}
    for name, ch in chans.items():
        cols = {"cos_B_ema": ch["cos_B_ema"].to_numpy(np.float64)}
        z = []
        for c in EV.ENS4_COLS:
            x = pd.Series(ch[c].to_numpy(np.float64))
            g = x.groupby(group)
            z.append(((x - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0.0).to_numpy())
        cols["ens4_zscore_mean"] = np.mean(z, axis=0)
        out[name] = {}
        for cn, v in cols.items():
            rr = own_rr(v, ans, group).reindex(mkey)
            out[name][cn] = {s: round(float(np.nanmean(rr.to_numpy()[masks[s]])), 4) for s in READ if masks[s].any()}
    return out


def main() -> int:
    man, mols_t, base, ens4 = EV.load_cube_parts()
    ans = pq.read_table(DEV04_CUBE / "base_candidates.parquet", columns=["is_answer"]).column(0).to_numpy().astype(bool)
    fold = base.molecule_id.astype(str).map(dict(zip(mols_t.molecule_id.astype(str), mols_t.fold.astype(str)))).to_numpy()
    dev = fold != "external_check"
    group = (base.dataset.astype(str) + "::" + base.molecule_id.astype(str)).to_numpy()
    chans: dict[str, pd.DataFrame] = {}
    keep = list(DC.KEY_COLS) + list(EV.ENS4_COLS)
    ctl = ens4[keep].copy()
    chans["headroom_control"] = ctl
    for name, cols, sd in (("oracle_b_first", ("cos_B_ema",), False), ("oracle_b_sd", ("cos_B_ema",), True),
                           ("oracle_all4_first", EV.ENS4_COLS, False)):
        ch = ens4[keep].copy()
        for c in cols:
            ch[c] = oracle_column(ens4[c].to_numpy(np.float64), ans, group, dev, sd_margin=sd)
        chans[name] = ch
    moved = {n: int(sum((~np.isclose(ch[c].to_numpy(), ens4[c].to_numpy(), equal_nan=True)).sum() for c in EV.ENS4_COLS)) for n, ch in chans.items()}
    log(f"rows moved per channel: {moved}")
    cube = WORK / "dev04_cube_headroom"
    WORK.mkdir(parents=True, exist_ok=True)
    EV.copy_cube(cube)
    for name, ch in chans.items():
        p = WORK / f"chan_{name}.parquet"
        pq.write_table(pa.Table.from_pandas(ch, preserve_index=False), p)
        DC.register_channel(cube, name, p, source=f"{EXP} headroom ({name})")
    out: dict[str, Any] = {}
    for name in chans:
        res = EV.run_judge(cube, name, WORK / f"judge_{name}.json", no_log=True)
        out[name] = {"verdict": res.get("verdict"), "slices": {m: {s: (res["report"].get(m) or {}).get(s) for s in READ} for m in EV.MODES}}
        nr = out[name]["slices"]["noref"]
        log(f"  {name}: " + ", ".join(f"{s} {nr[s]['diff']:+.4f}" for s in READ if nr.get(s) and nr[s].get("diff") is not None))
    cho = lambda n: (out[n]["slices"]["noref"].get("np_cho") or {}).get("diff")  # noqa: E731
    own = own_readings(chans, ans, group, mols_t)
    log(f"ranker's own MRR@25 on np_cho: " + ", ".join(f"{n} B {o['cos_B_ema'].get('np_cho')} ens4 {o['ens4_zscore_mean'].get('np_cho')}" for n, o in own.items()))
    ctl_zero = EV.control_reads_zero({"noref": out["headroom_control"]["slices"]["noref"]})
    conv = {}
    for n in ("oracle_b_first", "oracle_b_sd"):
        g_own = own[n]["cos_B_ema"]["np_cho"] - own["headroom_control"]["cos_B_ema"]["np_cho"]
        conv[n] = {"own_gain_np_cho": round(g_own, 4), "stack_gain_np_cho_noref": cho(n),
                   "kept_by_stack": round(cho(n) / g_own, 3) if g_own else None}
    rec = {"experiment": EXP, "what": __doc__.split("\n\n")[1], "rows_moved": moved, "control_reads_zero": ctl_zero, "readings": out,
           "own_mrr25": own, "conversion_b_alone": conv,
           "gate_np_cho_min_gain": EV.DECISION["np_cho_min_gain"],
           "ceiling_np_cho_noref": {"oracle_b_first": cho("oracle_b_first"), "oracle_b_sd": cho("oracle_b_sd"), "oracle_all4_first": cho("oracle_all4_first")},
           "gate_reachable_by_b_alone": bool((cho("oracle_b_sd") or 0.0) >= EV.DECISION["np_cho_min_gain"]),
           "casmi_files_read": 0, "judge_runs_logged": 0, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    RECORD.write_text(json.dumps(rec, indent=1, default=float) + "\n")
    log(f"ceiling on np_cho (noref): {rec['ceiling_np_cho_noref']}; control zero {ctl_zero}; gate reachable by B alone: {rec['gate_reachable_by_b_alone']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
