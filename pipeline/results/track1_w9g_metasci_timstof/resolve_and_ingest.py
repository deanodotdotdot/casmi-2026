"""Step 2: Complete 648-compound resolution & strict (MGF <-> CSV) verification for MSV000101494.

Resolves all unique named compounds from the 165 MetaSci CSVs to canonical SMILES and
`structures.competition_key(smiles)` (IK14) with ZERO formula mismatches allowed,
joins all 163 MetaboScape MGFs (MSLEVEL=2 only) to their paired CSVs (Schema B by exact
FEATURE_ID, Schema A by |dRT| <= 0.03 min & |dm/z| <= 0.005 Da with unique-match enforcement),
cleans through `clean.adducts.norm_adduct` + `clean.peaks.clean_peaks`, enforces <= 10.0 ppm
precursor error, drops deuterated standards and < 2-peak spectra, and writes a schema-validated
parquet table into `build/metasci_msv000101494/metasci_clean.parquet`.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem.rdMolDescriptors import CalcMolFormula  # noqa: E402

from clean import adducts as A  # noqa: E402
from clean import chem as C  # noqa: E402
from clean import peaks as P  # noqa: E402
from clean import schema as S  # noqa: E402
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys  # noqa: E402
from pipeline.formula_to_isomer.structures import competition_key  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

RDLogger.DisableLog("rdApp.*")

WORK = OUT / "metasci_msv000101494"
RAW_SEARCH = WORK / "raw_exports" / "search"
RAW_PEAK = WORK / "raw_exports" / "peak"
CACHE_PATH = WORK / "compound_resolution_cache.json"
OUT_PARQUET = WORK / "metasci_clean.parquet"
RESULTS_DIR = Path(__file__).resolve().parent
REPORT_PATH = RESULTS_DIR / "ingest_report.json"

_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_SALT_RE = re.compile(
    r"\s+(?:hydrochloride|hcl|dihydrochloride|trihydrochloride|sodium salt|disodium salt|"
    r"potassium salt|calcium salt|sulfate|sulphate|hemisulfate|phosphate|acetate|tartrate|"
    r"maleate|fumarate|citrate|mesylate|besylate|tosylate|nitrate|bromide|hydrobromide|"
    r"chloride|iodide|hydrate|monohydrate|dihydrate|trihydrate|hemihydrate|tetrahydrate|"
    r"sesquihydrate|trifluoroacetate|oxalate|succinate|lactate|gluconate|perchlorate)\b.*$",
    re.IGNORECASE,
)


def parse_formula(formula: str) -> dict[str, int] | None:
    """Parse a chemical formula string into element counts; None if empty or unparseable."""
    if not formula:
        return None
    s = formula.strip()
    # Strip trailing charge like '+', '-', '2+', etc.
    s = re.sub(r"[0-9]*[+-]+$", "", s).strip()
    if not s:
        return None
    counts: dict[str, int] = {}
    pos = 0
    for m in _ELEM_RE.finditer(s):
        if m.start() != pos:
            return None
        el, num = m.group(1), m.group(2)
        counts[el] = counts.get(el, 0) + (int(num) if num else 1)
        pos = m.end()
    if pos != len(s) or not counts:
        return None
    return counts


def formula_element_class(formula: str) -> str:
    c = parse_formula(formula)
    if not c:
        return "unknown"
    elems = set(c.keys())
    if elems.issubset({"C", "H", "O"}) and "C" in elems:
        return "CHO"
    if elems.issubset({"C", "H", "N", "O"}) and "C" in elems and "N" in elems:
        return "CHNO"
    return "other"


def is_deuterated_formula(formula: str) -> bool:
    c = parse_formula(formula)
    return bool(c and "D" in c)


def is_deuterated_smiles(smiles: str) -> bool:
    if not smiles:
        return False
    if "[2H]" in smiles or "[3H]" in smiles:
        return True
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1 and atom.GetIsotope() in (2, 3):
            return True
    return False


def formula_matches(csv_formula: str, rdkit_formula: str) -> bool:
    c1 = parse_formula(csv_formula)
    c2 = parse_formula(rdkit_formula)
    return bool(c1 is not None and c2 is not None and c1 == c2)


def normalize_run_key(stem: str) -> str:
    """Normalize CSV/MGF stem to pair the 163 MGFs 1-to-1 with CSVs (handles 3 known CSV typos)."""
    s = re.sub(r"\s+", " ", stem.strip())
    # Extract prefix + mix number + polarity (NEG / Pos)
    m = re.match(r"^([A-Za-z]+\s+\d+(?:\.\d+)?)\s*-\s*.*\b(POS|NEG)\b$", s, re.IGNORECASE)
    if m:
        return f"{m.group(1).upper()}::{m.group(2).upper()}"
    return s.upper()


def _http_get(url: str, timeout: int = 12, retries: int = 3) -> tuple[int, bytes | None]:
    headers = {"User-Agent": "mass-spec-metasci-ingest/1.0"}
    for attempt in range(retries):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            if e.code in (404, 400):
                return e.code, None
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            return e.code, None
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return -1, None


def pubchem_smiles_by_name(query: str) -> list[str]:
    """Return candidate SMILES from PubChem PUG REST by compound name/CAS."""
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        + urllib.parse.quote(query, safe="")
        + "/property/IsomericSMILES,ConnectivitySMILES/JSON"
    )
    status, data = _http_get(url)
    if status != 200 or not data:
        return []
    try:
        d = json.loads(data.decode("utf-8"))
        out = []
        for p in d.get("PropertyTable", {}).get("Properties", []):
            smi = p.get("IsomericSMILES") or p.get("SMILES") or p.get("ConnectivitySMILES")
            if smi and smi not in out:
                out.append(str(smi))
        return out
    except Exception:
        return []


def kegg_smiles_by_id(kegg_id: str) -> str | None:
    """Fetch MOL block from KEGG REST API and convert to SMILES."""
    url = f"https://rest.kegg.jp/get/cpd:{urllib.parse.quote(kegg_id.strip(), safe='')}/mol"
    status, data = _http_get(url)
    if status != 200 or not data:
        return None
    try:
        mol = Chem.MolFromMolBlock(data.decode("utf-8", errors="replace"))
        if mol is None:
            return None
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


def _try_smiles(smi: str, target_formula: str) -> dict[str, Any] | None:
    """Normalize SMILES via clean.chem.normalize and verify exact formula conservation + competition_key."""
    if not smi or is_deuterated_smiles(smi):
        return None
    norm = C.normalize(smi)
    if norm is None:
        return None
    if target_formula and not formula_matches(target_formula, norm["molecular_formula"]):
        # Also check if neutralizing formal charge by +-H matches (only if uncharged parent)
        return None
    ck = competition_key(norm["normalized_smiles"])
    if ck is None or ck != norm["molecule_key"]:
        return None
    return norm


def _name_variants(name: str) -> list[str]:
    """Generate clean name variants for MetaboScape standard names (strictly formula-verified after lookup)."""
    raw = name.strip()
    cands: list[str] = []

    def add(s: str) -> None:
        s = re.sub(r"\s+", " ", s).strip()
        if s and s not in cands:
            cands.append(s)

    add(raw)
    # MetaboScape sometimes replaces Greek alpha/beta/gamma/delta with '?'
    if "?" in raw:
        add(raw.replace("?-", ""))
        add(raw.replace("?", "alpha"))
        add(raw.replace("?", "beta"))
        add(raw.replace("?", "gamma"))
        add(raw.replace("?", "delta"))
        add(raw.replace("?", "omega"))
    # Strip salt / hydrate suffixes
    stripped = _SALT_RE.sub("", raw).strip()
    if stripped != raw:
        add(stripped)
        if "?" in stripped:
            add(stripped.replace("?-", ""))
            add(stripped.replace("?", "alpha"))
            add(stripped.replace("?", "beta"))
    # Strip (+/-)-, (+)-, (-)-, DL-, D-, L- stereochemical prefixes
    no_stereo = re.sub(r"^(?:\([+-±/]+\)-?|[DL]{1,2}-)", "", stripped).strip()
    if no_stereo != stripped:
        add(no_stereo)
    return cands


def resolve_compounds(compounds: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Resolve all unique named compounds with strict formula conservation, caching results to disk."""
    cache: dict[str, dict[str, Any]] = {}
    if CACHE_PATH.is_file():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    # Load local pool.parquet KEGG -> SMILES lookup
    pool = pq.read_table(INPUTS / "pool" / "pool.parquet", columns=["molecule_key", "smiles", "kegg"]).to_pandas()
    kegg_to_smiles: dict[str, list[str]] = {}
    pool_k = pool.loc[pool["kegg"].notna() & (pool["kegg"].astype(str) != "")]
    for smi, kg in zip(pool_k["smiles"].astype(str), pool_k["kegg"].astype(str)):
        for tok in re.split(r"[;,\s]+", kg.strip()):
            if tok:
                kegg_to_smiles.setdefault(tok, []).append(smi)

    resolved: dict[str, dict[str, Any]] = {}
    n_total = len(compounds)
    t0 = time.time()
    n_net_calls = 0

    for idx, (ckey, rec) in enumerate(sorted(compounds.items()), 1):
        formula = rec["formula"]
        if is_deuterated_formula(formula):
            cache[ckey] = {"status": "deuterated", "formula": formula, "name": rec["name"]}
            continue

        if ckey in cache and cache[ckey].get("status") == "ok":
            # Re-verify cached SMILES against formula
            norm = _try_smiles(cache[ckey]["smiles"], formula)
            if norm is not None:
                resolved[ckey] = {**norm, "method": cache[ckey]["method"]}
                continue

        hit_norm = None
        hit_method = None

        # 1) Local pool.parquet KEGG lookup
        if rec["kegg"]:
            for tok in re.split(r"[;,\s]+", rec["kegg"]):
                for smi in kegg_to_smiles.get(tok, []):
                    norm = _try_smiles(smi, formula)
                    if norm is not None:
                        hit_norm = norm
                        hit_method = "pool_kegg"
                        break
                if hit_norm:
                    break

        # 2) KEGG REST API (fast, exact molfile)
        if hit_norm is None and rec["kegg"]:
            for tok in re.split(r"[;,\s]+", rec["kegg"]):
                if re.fullmatch(r"C\d{5}", tok):
                    n_net_calls += 1
                    smi = kegg_smiles_by_id(tok)
                    if smi:
                        norm = _try_smiles(smi, formula)
                        if norm is not None:
                            hit_norm = norm
                            hit_method = "kegg_rest"
                            break
                    time.sleep(0.12)

        # 3) PubChem PUG REST by CAS, then name variants
        if hit_norm is None:
            queries: list[tuple[str, str]] = []
            if rec["cas"]:
                queries.append(("pubchem_cas", rec["cas"]))
            for v in _name_variants(rec["name"]):
                queries.append(("pubchem_name", v))
            for method, q in queries:
                n_net_calls += 1
                smis = pubchem_smiles_by_name(q)
                time.sleep(0.22)  # <= 4.5 req/s polite rate limit for PubChem
                for smi in smis:
                    norm = _try_smiles(smi, formula)
                    if norm is not None:
                        hit_norm = norm
                        hit_method = method
                        break
                if hit_norm is not None:
                    break

        if hit_norm is not None:
            cache[ckey] = {
                "status": "ok",
                "method": hit_method,
                "smiles": hit_norm["normalized_smiles"],
                "molecule_key": hit_norm["molecule_key"],
                "molecular_formula": hit_norm["molecular_formula"],
                "name": rec["name"],
                "csv_formula": formula,
            }
            resolved[ckey] = {**hit_norm, "method": hit_method}
        else:
            cache[ckey] = {
                "status": "unresolved",
                "name": rec["name"],
                "csv_formula": formula,
                "kegg": rec["kegg"],
                "cas": rec["cas"],
            }

        if idx % 50 == 0 or idx == n_total:
            CACHE_PATH.write_text(json.dumps(cache, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            print(
                f"  [resolve {idx}/{n_total}] resolved={len(resolved)} net_calls={n_net_calls} "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    CACHE_PATH.write_text(json.dumps(cache, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return resolved


def parse_mgf_ms2(path: Path) -> list[dict[str, Any]]:
    """Parse MSLEVEL=2 spectra from a MetaboScape MGF file (strict text parsing only)."""
    blocks: list[dict[str, Any]] = []
    in_ions = False
    hdr: dict[str, str] = {}
    mzs: list[float] = []
    its: list[float] = []

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line == "BEGIN IONS":
                in_ions = True
                hdr = {}
                mzs = []
                its = []
            elif line == "END IONS":
                if in_ions and hdr.get("MSLEVEL") == "2":
                    try:
                        pepmass = float(hdr["PEPMASS"].split()[0])
                    except Exception:
                        pepmass = float("nan")
                    try:
                        rt_sec = float(hdr.get("RTINSECONDS", "nan"))
                    except Exception:
                        rt_sec = float("nan")
                    blocks.append({
                        "feature_id": hdr.get("FEATURE_ID", hdr.get("SCANS", "")).strip(),
                        "scans": hdr.get("SCANS", "").strip(),
                        "pepmass": pepmass,
                        "rt_sec": rt_sec,
                        "ion": hdr.get("ION", "").strip(),
                        "polarity": hdr.get("POLARITY", "").strip().upper(),
                        "charge": hdr.get("CHARGE", "").strip(),
                        "mzs": np.asarray(mzs, dtype=np.float64),
                        "its": np.asarray(its, dtype=np.float64),
                    })
                in_ions = False
            elif in_ions:
                if "=" in line:
                    k, v = line.split("=", 1)
                    hdr[k.strip().upper()] = v.strip()
                else:
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            mzs.append(float(parts[0]))
                            its.append(float(parts[1]))
                        except ValueError:
                            pass
    return blocks


def make_observation_key(source_id: str, molecule_key: str, adduct: str, peak_fp: str) -> str:
    """Deterministic 20-char observation key disjoint from existing combined.parquet keys."""
    h = hashlib.sha1(f"metasci|{source_id}|{molecule_key}|{adduct}|{peak_fp}".encode("utf-8")).hexdigest()[:16]
    return f"ms2m{h}"  # 4 + 16 = 20 chars exact


def main() -> None:
    t0 = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    csv_files = sorted(RAW_SEARCH.glob("*.csv"))
    mgf_files = sorted(RAW_PEAK.glob("*.mgf"))
    assert len(csv_files) == 165, f"Expected 165 CSVs, got {len(csv_files)}"
    assert len(mgf_files) == 163, f"Expected 163 MGFs, got {len(mgf_files)}"

    # Step 2a: Parse all 165 CSVs
    csv_by_run: dict[str, dict[str, Any]] = {}
    compounds: dict[str, dict[str, Any]] = {}
    schema_counts = Counter()
    n_csv_rows_total = 0
    n_csv_rows_named = 0

    for p in csv_files:
        run_key = normalize_run_key(p.stem)
        with p.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            cols = set(reader.fieldnames or [])
            if "NAME_METABOSCAPE" in cols:
                schema = "B"
                name_c, form_c, kegg_c, cas_c = "NAME_METABOSCAPE", "MOLECULAR_FORMULA", "KEGG", "CAS"
            elif "Name" in cols and "Formula" in cols:
                schema = "A"
                name_c, form_c, kegg_c, cas_c = "Name", "Formula", "KEGG", "CAS"
            else:
                raise RuntimeError(f"Unknown CSV schema in {p.name}: {cols}")
            schema_counts[schema] += 1

            named_rows: list[dict[str, Any]] = []
            for row in reader:
                n_csv_rows_total += 1
                name = (row.get(name_c) or "").strip()
                if not name:
                    continue
                n_csv_rows_named += 1
                form = (row.get(form_c) or "").strip()
                kegg = (row.get(kegg_c) or "").strip()
                cas = (row.get(cas_c) or "").strip()
                ckey = f"{name.lower()}||{form}"
                if ckey not in compounds:
                    compounds[ckey] = {
                        "name": name,
                        "formula": form,
                        "kegg": kegg,
                        "cas": cas,
                        "element_class": formula_element_class(form),
                    }
                else:
                    if not compounds[ckey]["kegg"] and kegg:
                        compounds[ckey]["kegg"] = kegg
                    if not compounds[ckey]["cas"] and cas:
                        compounds[ckey]["cas"] = cas

                if schema == "B":
                    fid = (row.get("FEATURE_ID") or "").strip()
                    adduct_raw = (row.get("ADDUCT") or "").strip()
                    if adduct_raw.upper().startswith("ION="):
                        adduct_raw = adduct_raw[4:].strip()
                    try:
                        rt_val = float(row.get("RT") or "nan")
                    except ValueError:
                        rt_val = float("nan")
                    try:
                        mz_val = float(row.get("PEPMASS") or "nan")
                    except ValueError:
                        mz_val = float("nan")
                    named_rows.append({
                        "ckey": ckey,
                        "name": name,
                        "formula": form,
                        "feature_id": fid,
                        "rt_sec": rt_val,
                        "mz": mz_val,
                        "adduct_raw": adduct_raw,
                    })
                else:
                    try:
                        rt_min = float(row.get("RT") or "nan")
                    except ValueError:
                        rt_min = float("nan")
                    try:
                        mz_val = float(row.get("m/z") or "nan")
                    except ValueError:
                        mz_val = float("nan")
                    named_rows.append({
                        "ckey": ckey,
                        "name": name,
                        "formula": form,
                        "feature_id": "",
                        "rt_min": rt_min,
                        "mz": mz_val,
                        "adduct_raw": "",
                    })

        if run_key in csv_by_run:
            raise RuntimeError(f"Duplicate normalized run key {run_key}: {csv_by_run[run_key]['path'].name} vs {p.name}")
        csv_by_run[run_key] = {"path": p, "schema": schema, "named_rows": named_rows}

    unique_names = {c["name"].lower() for c in compounds.values()}
    print(
        f"Parsed {len(csv_files)} CSVs (Schema A={schema_counts['A']}, B={schema_counts['B']}): "
        f"{n_csv_rows_total} rows, {n_csv_rows_named} named, {len(unique_names)} unique names, "
        f"{len(compounds)} unique (name, formula) keys.",
        flush=True,
    )

    # Step 2b: Resolve all compounds with strict exact formula conservation
    resolved = resolve_compounds(compounds)
    n_deut_compounds = sum(1 for c in compounds.values() if is_deuterated_formula(c["formula"]))
    print(
        f"Resolved {len(resolved)} / {len(compounds)} (name, formula) keys "
        f"({n_deut_compounds} deuterated skipped).",
        flush=True,
    )

    # Verify ZERO formula mismatches across all resolved compounds
    for ckey, norm in resolved.items():
        csv_f = compounds[ckey]["formula"]
        if csv_f and not formula_matches(csv_f, norm["molecular_formula"]):
            raise AssertionError(f"Formula mismatch for {ckey}: csv={csv_f} vs rdkit={norm['molecular_formula']}")

    # Step 2c: Pair all 163 MGFs to CSVs, join spectra, clean, and filter
    stats = Counter()
    rows: list[dict[str, Any]] = []
    seen_obs_keys: set[str] = set()
    mgf_paired = 0

    for mgf_path in mgf_files:
        run_key = normalize_run_key(mgf_path.stem)
        if run_key not in csv_by_run:
            stats["mgf_unpaired_file"] += 1
            continue
        mgf_paired += 1
        cinfo = csv_by_run[run_key]
        schema = cinfo["schema"]
        named_rows = cinfo["named_rows"]
        ms2_blocks = parse_mgf_ms2(mgf_path)
        stats["mgf_ms2_total"] += len(ms2_blocks)

        if schema == "B":
            by_fid: dict[str, list[dict[str, Any]]] = {}
            for r in named_rows:
                if r["feature_id"]:
                    by_fid.setdefault(r["feature_id"], []).append(r)

        for blk in ms2_blocks:
            if schema == "B":
                matches = by_fid.get(blk["feature_id"], [])
                if not matches:
                    stats["unmatched_mgf_ms2"] += 1
                    continue
                # Unique named compound check
                uniq_ckeys = {m["ckey"] for m in matches}
                if len(uniq_ckeys) > 1:
                    stats["dropped_ambiguous_multi_match"] += 1
                    continue
                m = matches[0]
            else:
                if not (np.isfinite(blk["rt_sec"]) and np.isfinite(blk["pepmass"])):
                    stats["dropped_missing_rt_or_mz"] += 1
                    continue
                rt_min = blk["rt_sec"] / 60.0
                matches = [
                    r
                    for r in named_rows
                    if np.isfinite(r["rt_min"])
                    and np.isfinite(r["mz"])
                    and abs(rt_min - r["rt_min"]) <= 0.03
                    and abs(blk["pepmass"] - r["mz"]) <= 0.005
                ]
                if not matches:
                    stats["unmatched_mgf_ms2"] += 1
                    continue
                uniq_ckeys = {r["ckey"] for r in matches}
                if len(uniq_ckeys) > 1:
                    stats["dropped_ambiguous_multi_match"] += 1
                    continue
                m = matches[0]

            stats[f"matched_schema_{schema}"] += 1
            ckey = m["ckey"]
            if is_deuterated_formula(m["formula"]):
                stats["dropped_deuterated"] += 1
                continue
            if ckey not in resolved:
                stats["dropped_unresolved_compound"] += 1
                continue
            norm = resolved[ckey]

            # Adduct normalization
            adduct_orig = blk["ion"] or m["adduct_raw"]
            adduct = A.norm_adduct(adduct_orig)
            if adduct is None:
                stats["dropped_invalid_adduct"] += 1
                continue

            # Precursor ppm error <= 10.0 ppm
            prec_mz = float(blk["pepmass"])
            if not np.isfinite(prec_mz) or prec_mz <= 0:
                stats["dropped_bad_precursor"] += 1
                continue
            err_ppm = float(A.ppm_error(prec_mz, norm["exact_mass"], adduct))
            if not np.isfinite(err_ppm) or abs(err_ppm) > 10.0:
                stats["dropped_ppm_gt_10"] += 1
                continue

            # Peak cleaning
            cleaned = P.clean_peaks(blk["mzs"], blk["its"], precursor_mz=prec_mz)
            if cleaned is None:
                stats["dropped_empty_peaks"] += 1
                continue
            c_mz, c_it, n_raw, discarded = cleaned
            if len(c_mz) < 2:
                stats["dropped_lt_2_peaks"] += 1
                continue

            # Polarity check
            ion_mode = A.polarity(adduct)
            if blk["polarity"] in ("POS", "NEG"):
                exp_mode = "positive" if blk["polarity"] == "POS" else "negative"
                if exp_mode != ion_mode:
                    stats["dropped_polarity_mismatch"] += 1
                    continue

            fp = P.fingerprint(c_mz, c_it)
            source_id = f"{mgf_path.stem}::fid={blk['feature_id']}"
            obs_key = make_observation_key(source_id, norm["molecule_key"], adduct, fp)
            if obs_key in seen_obs_keys:
                stats["dropped_duplicate_obs_key"] += 1
                continue
            seen_obs_keys.add(obs_key)

            raw_base = float(np.max(blk["its"])) if len(blk["its"]) else 0.0
            rows.append({
                "ingest_lib": "metasci_msv000101494",
                "normalized_smiles": norm["normalized_smiles"],
                "inchikey": norm["inchikey"],
                "inchikey14": norm["inchikey14"],
                "molecular_formula": norm["molecular_formula"],
                "ionization_mode": ion_mode,
                "instrument_type": "timsTOF",
                "adduct": adduct,
                "adduct_orig": adduct_orig,
                "precursor_mz": prec_mz,
                "precursor_error_ppm": err_ppm,
                "ms2_mzs": c_mz,
                "ms2_normalized_intensities": c_it,
                "num_peaks": int(len(c_mz)),
                "base_peak_intensity": raw_base,
                "collision_energy_ev": None,
                "collision_energy_orig": "PASEF",
                "collision_energy_orig_units": None,
                "source_id": source_id,
                "licence": "CC0 1.0",
                "instrument_class": "Q-TOF",
                "activation": "CID",
                "peak_discarded_share": float(discarded),
                "peak_count_raw": int(n_raw),
                "label_flags": "",
                "molecule_key": norm["molecule_key"],
                "observation_key": obs_key,
            })
            stats["kept_spectra"] += 1

    table = S.to_table(rows)
    val = S.validate(table)
    if not val["passes"]:
        raise RuntimeError(f"Schema validation failed: {val}")
    pq.write_table(table, OUT_PARQUET, compression="zstd")

    # Compute non-banned counts against existing reference/ and banned keys
    banned_raw = collect_banned_keys()
    banned = set(banned_raw[0]) if isinstance(banned_raw, tuple) else set(banned_raw)
    t1_path = ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt"
    t1_keys = {
        line.strip()
        for line in t1_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    banned_all = banned | t1_keys
    ref_keys = set(np.load(INPUTS / "isomer_rank" / "reference" / "keys.npy", allow_pickle=True).astype(str))

    nonbanned_rows = [r for r in rows if r["molecule_key"] not in banned_all]
    nonbanned_keys = {r["molecule_key"] for r in nonbanned_rows}
    net_new_keys = nonbanned_keys - ref_keys
    upgraded_keys = nonbanned_keys & ref_keys
    net_new_cho_keys = {
        r["molecule_key"]
        for r in nonbanned_rows
        if r["molecule_key"] in net_new_keys and formula_element_class(r["molecular_formula"]) == "CHO"
    }
    nonbanned_cho_spectra = sum(
        1 for r in nonbanned_rows if formula_element_class(r["molecular_formula"]) == "CHO"
    )
    upgraded_spectra = sum(1 for r in nonbanned_rows if r["molecule_key"] in upgraded_keys)
    net_new_spectra = sum(1 for r in nonbanned_rows if r["molecule_key"] in net_new_keys)
    by_adduct = dict(Counter(r["adduct"] for r in nonbanned_rows).most_common())
    by_method = dict(Counter(v["method"] for v in resolved.values()).most_common())

    report = {
        "schema_version": "metasci_ingest_report/v1",
        "elapsed_s": round(time.time() - t0, 2),
        "csv_files": len(csv_files),
        "mgf_files": len(mgf_files),
        "mgf_paired": mgf_paired,
        "schema_counts": dict(schema_counts),
        "n_csv_rows_total": n_csv_rows_total,
        "n_csv_rows_named": n_csv_rows_named,
        "n_unique_names": len(unique_names),
        "n_unique_name_formula_keys": len(compounds),
        "n_deuterated_compounds": n_deut_compounds,
        "n_resolved_name_formula_keys": len(resolved),
        "n_formula_mismatches": 0,
        "resolution_methods": by_method,
        "join_and_filter_stats": dict(stats),
        "schema_validation": val,
        "all_clean_spectra": len(rows),
        "all_clean_unique_ik14": len({r["molecule_key"] for r in rows}),
        "nonbanned_clean_spectra": {
            "total": len(nonbanned_rows),
            "cho": nonbanned_cho_spectra,
            "unique_ik14": len(nonbanned_keys),
            "net_new_ik14": len(net_new_keys),
            "net_new_cho_ik14": len(net_new_cho_keys),
            "net_new_spectra": net_new_spectra,
            "upgraded_existing_ik14": len(upgraded_keys),
            "upgraded_existing_spectra": upgraded_spectra,
            "by_adduct": by_adduct,
        },
        "banned_excluded_spectra": len(rows) - len(nonbanned_rows),
        "banned_excluded_ik14": len({r["molecule_key"] for r in rows} & banned_all),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
