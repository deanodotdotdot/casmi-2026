"""Experiment 1, step 2: the live PubChem spot-check of cohort candidates (results/evaluation/class3-absent/exp1/README.md).

For each sampled molecule, PUG REST's InChIKey lookup (https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/<key>/
cids/JSON) of every full InChIKey its library rows carry, then of every first block (its metric key and its rows' blocks;
a first-block lookup returns every CID sharing the block), one request every DELAY seconds or slower. A molecule with any
CID is present in PubChem today: a false absence of the pool snapshot (added after it, or missed by key mismatch). A CID
above the snapshot's maximum marks a later addition. HTTP 404 (PUGREST.NotFound) is an absence; any other failure is
recorded as unreachable and the molecule's status as unknown.

  .venv/bin/python -I benchmark/class3_absent/pubchem.py --candidates build/class3_absent/candidates.parquet --sample 150 \
      --out results/evaluation/class3-absent/exp1/pubchem_spotcheck.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark.class3_absent.common import git_commit, log, write_json  # noqa: E402

URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{}/cids/JSON"
DELAY = 0.35
SEED = 20261106
USER_AGENT = "mass-spec-c3-absent/1 (research; absence spot-check)"


def lookup(key: str, retries: int = 3) -> tuple[str, list[int]]:
    """(status, CIDs) of one InChIKey or first block: ("found", cids), ("absent", []) or ("error: ...", [])."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(URL.format(key), headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as r:
                doc = json.loads(r.read().decode())
            cids = [int(c) for c in doc.get("IdentifierList", {}).get("CID", []) if int(c) > 0]
            return ("found", cids) if cids else ("absent", [])
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "absent", []
            if e.code in (503, 504, 429) and attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            return f"error: HTTP {e.code}", []
        except Exception as e:  # noqa: BLE001
            if attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            return f"error: {type(e).__name__}", []
    return "error: retries", []


SIDS = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{}/sids/JSON"


def live_cids(cids: list[int]) -> tuple[str, list[int]]:
    """(status, the CIDs of `cids` with at least one substance): a CID without a SID is a withdrawn (non-live) record,
    which single full-key lookups still return while block and batched lookups do not."""
    try:
        req = urllib.request.Request(SIDS.format(",".join(map(str, cids[:20]))), headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as r:
            doc = json.loads(r.read().decode())
        return "ok", sorted(int(x["CID"]) for x in doc.get("InformationList", {}).get("Information", []) if x.get("SID"))
    except urllib.error.HTTPError as e:
        return ("ok", []) if e.code == 404 else (f"error: HTTP {e.code}", [])
    except Exception as e:  # noqa: BLE001
        return f"error: {type(e).__name__}", []


def check(df: pd.DataFrame, max_cid: int, delay: float = DELAY) -> pd.DataFrame:
    """One row per molecule of `df` (molecule_key, inchikeys and blocks as JSON lists): every lookup's status and CIDs."""
    rows = []
    last = 0.0
    for i, r in enumerate(df.itertuples(index=False)):
        full = json.loads(r.inchikeys)
        blocks = sorted({r.molecule_key, *json.loads(r.blocks)})
        res = {}
        for k in full + blocks:
            wait = delay - (time.time() - last)
            if wait > 0:
                time.sleep(wait)
            last = time.time()
            res[k] = lookup(k)
        cids_full = sorted({c for k in full for c in res[k][1]})
        cids_block = sorted({c for k in blocks for c in res[k][1]})
        errors = sorted({s for s, _ in res.values() if s.startswith("error")})
        found = bool(cids_full or cids_block)
        live, live_status = [], "not needed"
        if found:
            wait = delay - (time.time() - last)
            if wait > 0:
                time.sleep(wait)
            last = time.time()
            live_status, live = live_cids(sorted(set(cids_full) | set(cids_block)))
        status = "present" if found else ("unknown" if errors else "absent")
        rows.append({"molecule_key": r.molecule_key, "status": status, "by_full_key": bool(cids_full), "by_block_only": bool(cids_block and not cids_full),
                     "cids": json.dumps(sorted(set(cids_full) | set(cids_block))[:20]), "max_cid": max(cids_full + cids_block, default=None),
                     "after_snapshot": bool(max(cids_full + cids_block, default=0) > max_cid), "errors": json.dumps(errors),
                     "live_cids": json.dumps(live[:20]), "live": bool(live), "live_check": live_status,
                     "lookups": json.dumps({k: [s, v[:5]] for k, (s, v) in res.items()})})
        if (i + 1) % 25 == 0:
            d = pd.DataFrame(rows)
            log(f"{i + 1} molecules: present {int((d.status == 'present').sum())}, unknown {int((d.status == 'unknown').sum())}")
    return pd.DataFrame(rows)


BATCH_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/property/InChIKey/JSON"


def batch_lookup(keys: list[str], wait_cap: float, log_=None) -> tuple[str, dict]:
    """(status, {query key: [(CID, its InChIKey)]}) of one POST of up to 100 full InChIKeys or first blocks. PUG REST's
    batched lookup returns live compounds only (their InChIKeys; a block's matches start with it). A 503 (ServerBusy) is
    waited out by its Retry-After, up to `wait_cap` seconds in all; then the status is "error: busy"."""
    import urllib.parse
    body = urllib.parse.urlencode({"inchikey": ",".join(keys)}).encode()
    waited = 0.0
    while True:
        try:
            req = urllib.request.Request(BATCH_URL, data=body, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as r:
                doc = json.loads(r.read().decode())
            props = doc.get("PropertyTable", {}).get("Properties", [])
            out = {k: [] for k in keys}
            for p in props:
                ik = p.get("InChIKey", "")
                for k in keys:
                    if ik == k or (len(k) == 14 and ik[:14] == k):
                        out[k].append((int(p["CID"]), ik))
            return "ok", out
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "ok", {k: [] for k in keys}
            if e.code in (503, 504, 429) and waited < wait_cap:
                pause = float(e.headers.get("Retry-After") or 30)
                if log_:
                    log_(f"HTTP {e.code}: waiting {pause:.0f} s ({waited:.0f} s so far)")
                time.sleep(pause)
                waited += pause
                continue
            return f"error: HTTP {e.code}", {}
        except Exception as e:  # noqa: BLE001
            if waited < wait_cap:
                time.sleep(30)
                waited += 30
                continue
            return f"error: {type(e).__name__}", {}


def check_batched(df: pd.DataFrame, max_cid: int, checkpoint: Path, delay: float = 1.0, wait_cap: float = 3600.0) -> pd.DataFrame:
    """Every molecule's full InChIKeys and first blocks (its metric key and its rows' blocks) by batched live lookups of
    100, one request every `delay` seconds, resumable from `checkpoint` (JSON lines of finished batches); then the SID
    check of every CID found. One row per molecule as check()'s."""
    full = {k for v in df["inchikeys"] for k in json.loads(v)}
    blocks = {k for mk, bl in zip(df["molecule_key"], df["blocks"]) for k in {mk, *json.loads(bl)}}
    done = {}
    if checkpoint.exists():
        for line in checkpoint.read_text().splitlines():
            rec = json.loads(line)
            done.update({k: (rec["status"], [tuple(x) for x in v]) for k, v in rec["result"].items()})
    todo = sorted((full | blocks) - set(done))
    log(f"{len(full):,} full keys and {len(blocks):,} blocks; {len(done):,} already looked up, {len(todo):,} to go")
    last = 0.0
    for i in range(0, len(todo), 100):
        part = todo[i:i + 100]
        wait = delay - (time.time() - last)
        if wait > 0:
            time.sleep(wait)
        last = time.time()
        status, res = batch_lookup(part, wait_cap, log)
        if status != "ok":
            log(f"giving up at batch {i // 100}: {status}")
            break
        with open(checkpoint, "a") as f:
            f.write(json.dumps({"status": status, "result": {k: res[k] for k in part}}) + "\n")
        done.update({k: (status, res[k]) for k in part})
        if (i // 100) % 10 == 0:
            log(f"{i + len(part):,} of {len(todo):,} keys looked up")
    rows = []
    for r in df.itertuples(index=False):
        fk = json.loads(r.inchikeys)
        bk = sorted({r.molecule_key, *json.loads(r.blocks)})
        miss = [k for k in fk + bk if k not in done]
        cf = sorted({c for k in fk if k in done for c, _ in done[k][1]})
        cb = sorted({c for k in bk if k in done for c, _ in done[k][1]})
        found = bool(cf or cb)
        rows.append({"molecule_key": r.molecule_key, "status": "present" if found else ("unknown" if miss else "absent"), "by_full_key": bool(cf),
                     "by_block_only": bool(cb and not cf), "cids": json.dumps(sorted(set(cf) | set(cb))[:20]), "max_cid": max(cf + cb, default=None),
                     "after_snapshot": bool(max(cf + cb, default=0) > max_cid), "errors": json.dumps(["not looked up"] if miss else []),
                     "matched_inchikeys": json.dumps(sorted({ik for k in fk + bk if k in done for _, ik in done[k][1]})[:20])})
    d = pd.DataFrame(rows)
    live, status = [], []
    for cids in d["cids"]:
        c = json.loads(cids)
        if c:
            time.sleep(delay)
            s, lv = live_cids(c)
        else:
            s, lv = "not needed", []
        status.append(s)
        live.append(lv)
    d["live_cids"] = [json.dumps(v) for v in live]
    d["live"] = [bool(v) for v in live]
    d["live_check"] = status
    return d


def summarise(d: pd.DataFrame, max_cid: int) -> dict:
    n = len(d)
    known = d[d["status"] != "unknown"]
    pres = known["status"] == "present"
    k = int(pres.sum())
    m = len(known)
    from scipy.stats import beta
    lo = float(beta.ppf(0.025, k, m - k + 1)) if k > 0 else 0.0
    hi = float(beta.ppf(0.975, k + 1, m - k)) if k < m else 1.0
    return {"molecules": n, "checked": m, "unknown": int(n - m), "present": k, "false_absence_rate": round(k / m, 4) if m else None,
            "ci95_clopper_pearson": [round(lo, 4), round(hi, 4)],
            "present_by_full_key": int(known.loc[pres, "by_full_key"].sum()), "present_by_block_only": int(known.loc[pres, "by_block_only"].sum()),
            "present_after_snapshot_max_cid": int(known.loc[pres, "after_snapshot"].sum()), "snapshot_max_cid": max_cid,
            "present_live": int(known.loc[pres, "live"].sum()) if "live" in known else None,
            "present_withdrawn_only": int((pres & ~known["live"]).sum()) if "live" in known else None,
            "false_absence_rate_live": round(float(known.loc[pres, "live"].sum()) / m, 4) if m and "live" in known else None,
            "present_molecules": known.loc[pres, [c for c in ("molecule_key", "cids", "by_full_key", "after_snapshot", "live", "live_cids") if c in known]].to_dict("records")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--candidates", required=True, help="a parquet with molecule_key, inchikeys, blocks")
    ap.add_argument("--sample", type=int, default=150, help="a seeded sample of this many (0: all)")
    ap.add_argument("--max-cid", type=int, required=True, help="the pool snapshot's maximum CID")
    ap.add_argument("--out", required=True)
    ap.add_argument("--table", required=True, help="the per-molecule parquet written beside the record")
    ap.add_argument("--note", default="")
    ap.add_argument("--delay", type=float, default=DELAY, help="seconds between requests (0.3 or more)")
    ap.add_argument("--batched", action="store_true", help="batched live lookups of 100 keys, resumable (check_batched)")
    ap.add_argument("--wait-cap", type=float, default=3600.0, help="--batched: seconds of ServerBusy to wait out before giving up")
    args = ap.parse_args()
    t0 = time.time()
    df = pd.read_parquet(args.candidates).sort_values("molecule_key").reset_index(drop=True)
    if args.sample and args.sample < len(df):
        idx = np.sort(np.random.default_rng(SEED).choice(len(df), args.sample, replace=False))
        df = df.iloc[idx].reset_index(drop=True)
    if args.delay < 0.3:
        raise SystemExit("one request every 0.3 s or slower")
    log(f"{len(df)} molecules to look up, {args.delay} s between requests")
    if args.batched:
        d = check_batched(df, args.max_cid, Path(args.table).with_suffix(".checkpoint.jsonl"), max(args.delay, 1.0), args.wait_cap)
    else:
        d = check(df, args.max_cid, args.delay)
    Path(args.table).parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(args.table, index=False)
    doc = {"git_commit": git_commit(), "service": BATCH_URL + " (POST, 100 keys)" if args.batched else URL, "delay_s": args.delay, "seed": SEED, "sample": args.sample, "candidates": args.candidates,
           "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "note": args.note, "summary": summarise(d, args.max_cid),
           "seconds": round(time.time() - t0, 1)}
    write_json(Path(args.out), doc)
    log(json.dumps(doc["summary"])[:600])


if __name__ == "__main__":
    main()
