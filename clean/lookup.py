"""Structures for records that carry only an InChIKey (CBIO, TIMS-Bench): the key's first block is looked up in train,
then in COCONUT, then in a cached PubChem answer (results/clean/pubchem_inchikey_cache.json, filled once by
`python -I clean/lookup.py fetch <key>...`; every answer is verified by recomputing the key from the returned SMILES).
The combined table never depends on the network: a key absent from the cache is simply unresolved."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import json
import time
import urllib.request
from functools import lru_cache

import pyarrow.csv as pc
import pyarrow.parquet as pq

from clean import DATA, RESULTS
from clean.chem import normalize

CACHE = RESULTS / "pubchem_inchikey_cache.json"


@lru_cache(maxsize=None)
def train_structures() -> dict:
    """inchikey14 -> normalized_smiles of train (first occurrence)."""
    t = pq.read_table(DATA / "competition" / "train.parquet", columns=["inchikey14", "normalized_smiles"])
    out = {}
    for k, s in zip(t.column("inchikey14").to_pylist(), t.column("normalized_smiles").to_pylist()):
        if k and s and k not in out:
            out[k] = s
    return out


@lru_cache(maxsize=None)
def coconut_structures() -> dict:
    """inchikey14 -> canonical_smiles of COCONUT 2.0."""
    f = next(DATA.glob("coconut/*.csv"))
    t = pc.read_csv(f, convert_options=pc.ConvertOptions(include_columns=["standard_inchi_key", "canonical_smiles"]))
    out = {}
    for k, s in zip(t.column("standard_inchi_key").to_pylist(), t.column("canonical_smiles").to_pylist()):
        if k and s and k[:14] not in out:
            out[k[:14]] = s
    return out


def cache() -> dict:
    return json.loads(CACHE.read_text()) if CACHE.exists() else {}


def resolver():
    """A function InChIKey -> normalised structure dict (or None) over the three tables; results memoised per key."""
    memo: dict = {}
    pub = cache()

    def resolve(inchikey: str):
        k14 = (inchikey or "").strip()[:14]
        if len(k14) != 14:
            return None
        if k14 in memo:
            return memo[k14]
        smiles = train_structures().get(k14) or coconut_structures().get(k14) or (pub.get(k14) or {}).get("smiles")
        c = normalize(smiles) if smiles else None
        memo[k14] = c if c and c["inchikey14"] == k14 else None
        return memo[k14]
    return resolve


def fetch(keys: list[str], delay: float = 0.25) -> dict:
    """Query PubChem's REST API for the given InChIKeys (full key first, then the stereo-free form) and add the
    verified answers to the cache; returns the cache."""
    pub = cache()
    for key in keys:
        key = key.strip()
        k14 = key[:14]
        if k14 in pub:
            continue
        answer = {"smiles": None, "cid": None, "queried": [], "date": time.strftime("%Y-%m-%d")}
        for q in dict.fromkeys([key, f"{k14}-UHFFFAOYSA-N"]):
            answer["queried"].append(q)
            url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{q}/property/SMILES,ConnectivitySMILES/JSON"
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "mass-spec-cleaning/1.0"}), timeout=30) as r:
                    props = json.load(r)["PropertyTable"]["Properties"]
            except Exception as e:  # noqa: BLE001 - 404 means not found; anything else is logged and skipped
                print(f"{q}: {type(e).__name__}: {str(e)[:80]}", file=sys.stderr)
                time.sleep(delay)
                continue
            for p in props:
                smi = p.get("SMILES") or p.get("ConnectivitySMILES")
                c = normalize(smi) if smi else None
                if c and c["inchikey14"] == k14:
                    answer.update(smiles=c["normalized_smiles"], cid=p.get("CID"))
                    break
            time.sleep(delay)
            if answer["smiles"]:
                break
        pub[k14] = answer
        print(f"{k14}: {'resolved CID ' + str(answer['cid']) if answer['smiles'] else 'not found'}", file=sys.stderr)
    RESULTS.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(pub, indent=1, sort_keys=True) + "\n")
    return pub


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "fetch":
        fetch(sys.argv[2:])
    else:
        print(__doc__)
