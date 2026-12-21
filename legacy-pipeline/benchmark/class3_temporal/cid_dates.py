"""The time proxy (experiment 1, step 1): PubChem CID creation dates from PUG REST, how monotone they are in the CID, and
the CIDs at which given dates begin (bisection).

  sample    about 40 CIDs spread over 1 to 179M, denser above 140M (SAMPLE below); a CID without a live record is
            replaced by the next live one (at most DEAD_SCAN tries)
  bisect    for each target date, the first live CID found with a creation date on or after it, by bisection between
            the sample's bracketing CIDs, to within BISECT_TOL CIDs; then LOCAL live CIDs on each side of it as a local
            monotonicity check
  record    results/evaluation/class3-temporal/exp1/cid_dates.json: every fetched (CID, date), the sample's Kendall tau
            and adjacent inversions, the cutoffs, and the snapshot's last CID's date

Polite: one request every PAUSE_S seconds or slower, a generic user agent, a back-off on HTTP 503.

  .venv/bin/python -I benchmark/class3_temporal/cid_dates.py
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402

from benchmark.class3_temporal import EXP1  # noqa: E402

URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/dates/JSON"
AGENT = "mass-spec-research-client/1.0 (CID date sample)"
PAUSE_S = 0.35
DEAD_SCAN = 25
BISECT_TOL = 2_000
LOCAL = 4
SAMPLE = [1, 1_000_000, 5_000_000, 10_000_000, 20_000_000, 30_000_000, 45_000_000, 60_000_000, 75_000_000, 90_000_000, 100_000_000,
          110_000_000, 120_000_000, 130_000_000, 135_000_000] + [int(x) for x in np.linspace(140_000_000, 179_200_000, 25)]
TARGETS = ["2023-01-01", "2023-07-01", "2024-01-01", "2024-07-01", "2025-01-01"]
POOL_MAX_CID = 179_257_103  # build/pool/pool.parquet's largest CID (the manager's census)

_last = [0.0]
_cache: dict[int, str | None] = {}


def fetch(cid: int) -> str | None:
    """The CID's creation date (ISO) or None when PubChem has no live record of it."""
    if cid in _cache:
        return _cache[cid]
    for attempt in range(6):
        wait = PAUSE_S - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        req = urllib.request.Request(URL.format(cid=cid), headers={"User-Agent": AGENT})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                doc = json.loads(r.read().decode())
            info = doc["InformationList"]["Information"][0]
            d = info.get("CreationDate")
            _cache[cid] = f"{d['Year']:04d}-{d['Month']:02d}-{d['Day']:02d}" if d else None
            return _cache[cid]
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                _cache[cid] = None
                return None
            time.sleep(5 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError):
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"PubChem did not answer for CID {cid}")


def live(cid: int, scan: int = DEAD_SCAN) -> tuple[int, str] | None:
    """The first CID at or after `cid` with a creation date, and the date."""
    for c in range(cid, cid + scan):
        d = fetch(c)
        if d:
            return c, d
    return None


def kendall_tau(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    s, n = 0.0, 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            s += np.sign(x[j] - x[i]) * np.sign(y[j] - y[i])
            n += 1
    return float(s / n) if n else float("nan")


def ordinal(d: str) -> int:
    return dt.date.fromisoformat(d).toordinal()


def bisect(target: str, points: list[tuple[int, str]]) -> dict:
    """The first live CID found with a date >= target, between the sample's bracketing points."""
    t = ordinal(target)
    pts = sorted(points)
    below = [c for c, d in pts if ordinal(d) < t]
    above = [c for c, d in pts if ordinal(d) >= t]
    lo = max(below) if below else 1
    hi_cands = [c for c in above if c > lo]
    if not hi_cands:
        return {"target": target, "first_cid": None, "note": "no sampled CID on or after the target"}
    hi = min(hi_cands)
    steps = 0
    while hi - lo > BISECT_TOL:
        mid = (lo + hi) // 2
        got = live(mid)
        steps += 1
        if got is None or got[0] >= hi:
            break
        c, d = got
        if ordinal(d) < t:
            lo = c
        else:
            hi = c
    local = []
    for c0 in [lo - k * BISECT_TOL * 25 for k in range(LOCAL, 0, -1)] + [hi + k * BISECT_TOL * 25 for k in range(1, LOCAL + 1)]:
        got = live(max(1, c0))
        if got:
            local.append({"cid": got[0], "date": got[1], "side": "below" if c0 < lo else "above",
                          "consistent": (ordinal(got[1]) < t) == (c0 < lo)})
    return {"target": target, "first_cid": hi, "first_cid_date": _cache.get(hi), "last_cid_before": lo, "last_cid_before_date": _cache.get(lo),
            "bisection_steps": steps, "tolerance_cids": BISECT_TOL, "local_check": local,
            "local_consistent": all(x["consistent"] for x in local)}


def main() -> None:
    t0 = time.time()
    sample = []
    for c in SAMPLE:
        got = live(c)
        if got:
            sample.append({"requested": c, "cid": got[0], "date": got[1]})
        print(f"{c}: {got}", flush=True)
    cids = [s["cid"] for s in sample]
    days = [ordinal(s["date"]) for s in sample]
    inv = [(sample[i]["cid"], sample[i]["date"], sample[i + 1]["cid"], sample[i + 1]["date"]) for i in range(len(sample) - 1) if days[i + 1] < days[i]]
    tau = kendall_tau(cids, days)
    points = [(s["cid"], s["date"]) for s in sample]
    cuts = {}
    for target in TARGETS:
        cuts[target] = bisect(target, points)
        print(json.dumps(cuts[target]), flush=True)
    snap = live(POOL_MAX_CID)
    rec = {"source": "PubChem PUG REST compound/cid/<cid>/dates/JSON (CreationDate)", "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "pause_s": PAUSE_S, "requests": len(_cache), "sample": sample, "sample_kendall_tau": round(tau, 4),
           "sample_adjacent_inversions": [{"cid_a": a, "date_a": b, "cid_b": c, "date_b": d} for a, b, c, d in inv],
           "monotone_in_sample": not inv, "cutoffs": cuts, "pool_max_cid": POOL_MAX_CID, "pool_max_cid_live": snap,
           "all_fetched": {str(k): v for k, v in sorted(_cache.items())}, "seconds": round(time.time() - t0, 1)}
    EXP1.mkdir(parents=True, exist_ok=True)
    (EXP1 / "cid_dates.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(f"tau {tau:.4f}, inversions {len(inv)}, {len(_cache)} requests, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
