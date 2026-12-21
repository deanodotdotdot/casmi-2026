"""Audit recovered CASMI 2017 identities and source completeness, without enrolling or scoring them.

Run with -I and --input-root pointing at the checkout containing the existing data/build snapshots.
Only CSV, TSV, text, ZIP members and Parquet are read. ZIP members are never extracted or executed.
The output directory must not exist: completed evidence is immutable.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import re
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from rdkit import rdBase

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from clean.chem import normalize, normalize_many  # noqa: E402

ARCHIVES = {
    "challenges-001-045-ms-mgf-20170908.zip": ("ms1", range(1, 46)),
    "challenges-001-045-msms-mgf-20170908.zip": ("ms2", range(1, 46)),
    "challenges-046-243-msms-mgf-20170522.zip": ("ms2", range(46, 244)),
}
MSG = "build/rankers/glacier/downloads/msg_all_extracted/data/msg_all"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return {"bytes": Path(path).stat().st_size, "sha256": h.hexdigest()}


def key_lines(path):
    return {s for line in Path(path).read_text().splitlines() if (s := line.strip()) and not s.startswith("#")}


def clean_solution_smiles(value):
    # The organiser's first 45 SMILES end in the literal two characters backslash + t.
    return value.strip().removesuffix(r"\t").strip()


def read_mgf(text):
    """One challenge spectrum. Preserve a blank precursor as missing, never derive it from its answer."""
    meta, peaks, active, blocks = {}, [], False, 0
    for line in text.splitlines():
        s = line.strip()
        if s == "BEGIN IONS":
            if active:
                raise ValueError("nested BEGIN IONS")
            active, blocks = True, blocks + 1
        elif s == "END IONS":
            if not active:
                raise ValueError("END IONS without BEGIN IONS")
            active = False
        elif active and "=" in s:
            k, v = s.split("=", 1)
            meta[k] = v.strip()
        elif active and s and not s.startswith("#"):
            mz, intensity = map(float, s.split())
            if not (math.isfinite(mz) and math.isfinite(intensity) and mz > 0 and intensity >= 0):
                raise ValueError(f"invalid peak: {s}")
            peaks.append((mz, intensity))
    if active or blocks != 1 or not peaks or max(i for _, i in peaks) <= 0:
        raise ValueError("expected one complete, nonempty spectrum")
    precursor = float(meta["PEPMASS"].split()[0]) if meta.get("PEPMASS") else None
    if precursor is not None and not (math.isfinite(precursor) and precursor > 0):
        raise ValueError("invalid precursor")
    return {"n_peaks": len(peaks), "precursor_mz": precursor, "charge": meta.get("CHARGE"),
            "rt_seconds": meta.get("RTINSECONDS"), "max_intensity_peak_mz": max(peaks, key=lambda p: p[1])[0]}


def source_inventory(data):
    inventory = []
    for archive, (level, expected) in ARCHIVES.items():
        found = []
        with zipfile.ZipFile(data / archive) as z:
            if sum(i.file_size for i in z.infolist()) > 100_000_000 or z.testzip() is not None:
                raise ValueError(f"invalid or unexpectedly large ZIP: {archive}")
            summaries = [n for n in z.namelist() if n.endswith(".csv")]
            if len(summaries) != 1:
                raise ValueError(f"expected one summary in {archive}")
            summary = {r["challengename"]: r for r in csv.DictReader(io.StringIO(z.read(summaries[0]).decode()), delimiter="\t")}
            for name in z.namelist():
                if not name.endswith(".mgf"):
                    continue
                match = re.fullmatch(r"challenge-(\d{3})-ms(?:ms)?\.mgf", Path(name).name)
                if not match:
                    raise ValueError(f"unexpected spectrum name: {name}")
                number = int(match[1])
                found.append(number)
                raw = z.read(name)
                record = read_mgf(raw.decode())
                label = summary[f"challenge-{number:03d}"]
                # The MS1 archive repeats MS2 peak counts. Preserve inconsistent MS2 metadata as a flag.
                inventory.append({"challenge": number, "ms_level": level, "archive": archive, "member": name,
                                  "member_sha256": hashlib.sha256(raw).hexdigest(), **record,
                                  "summary_ms2_n_peaks": int(label["nPeaks"]),
                                  "ms2_peak_count_mismatch": level == "ms2" and record["n_peaks"] != int(label["nPeaks"]),
                                  "summary_precursor_mz": float(label["PRECURSOR_MZ"]),
                                  "summary_ion_mode": label["ION_MODE"]})
        if sorted(found) != list(expected):
            raise ValueError(f"missing/duplicate challenge files in {archive}")
    return pd.DataFrame(inventory)


def identity_table(data):
    rows = []
    for r in csv.DictReader((data / "CASMI-solutions.csv").open()):
        number = int(r["Challenge"].removeprefix("challenge-"))
        smiles = clean_solution_smiles(r["SMILES"])
        s, i = normalize(smiles), normalize(r["InChI"])
        if s is None or i is None or s["molecule_key"] != i["molecule_key"]:
            raise ValueError(f"unresolved SMILES/InChI identity: {number}")
        if s["n_fragments"] != 1:
            raise ValueError(f"review multi-component answer before enrollment: {number}")
        rows.append({"challenge": number, "group": "001-045" if number <= 45 else "046-243",
                     "molecule_key": s["molecule_key"], "normalized_smiles": s["normalized_smiles"],
                     "formula": s["molecular_formula"], "exact_mass": s["exact_mass"],
                     "source_inchikey14": r["InChIkey"][:14], "pubchem_cid_2017": r["PubChem CID"],
                     "original_contest_excluded": number == 15})
    if sorted(r["challenge"] for r in rows) != list(range(1, 244)):
        raise ValueError("answer key must contain each challenge exactly once")
    return pd.DataFrame(rows)


def grouped_values(frame, key, value):
    return frame.groupby(key)[value].agg(lambda v: ";".join(sorted(set(str(x) for x in v)))).to_dict()


def summarize(molecules, challenges):
    fields = [c for c in molecules.columns if c.startswith("in_") or c.startswith("absent_")]
    return {"challenges": len(challenges), "unique_molecules": len(molecules),
            **{c: int(molecules[c].sum()) for c in fields},
            "absent_from_audited_corpora_and_prior_evaluation_keys": molecules.loc[
                molecules["absent_from_audited_corpora_and_prior_evaluation"], "molecule_key"].tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data/casmi2017")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out exists; choose a new evidence directory")
    input_root = args.input_root.resolve()
    data = args.data.resolve()
    inputs = {}

    def tracked(relative):
        path = input_root / relative
        inputs[relative] = path
        return path

    print("Validating source archives and answer identities", flush=True)
    spectra = source_inventory(data)
    challenges = identity_table(data)
    acquisition = pd.read_csv(data / "Chal1to45Summary.csv").rename(columns={"ChalNo": "challenge"})
    challenges = challenges.merge(acquisition[["challenge", "Description", "CollisionEnergy(eV)"]], on="challenge", how="left", validate="1:1")
    combined = pd.read_parquet(tracked("build/clean/combined.parquet"),
                               columns=["normalized_smiles", "molecule_key", "ingest_lib", "inchikey14"])
    mapping = combined[["normalized_smiles", "molecule_key"]].drop_duplicates()
    if mapping.normalized_smiles.duplicated().any():
        raise ValueError("ambiguous existing SMILES to molecule_key map")
    known = dict(zip(mapping.normalized_smiles, mapping.molecule_key))
    train = pd.read_parquet(tracked("data/competition/train.parquet"), columns=["normalized_smiles", "ingest_lib", "inchikey14"])
    msg = pd.read_csv(tracked(f"{MSG}/labels.tsv"), sep="\t", usecols=["spec", "smiles", "inchikey"])
    splits = pd.read_csv(tracked(f"{MSG}/splits/split.tsv"), sep="\t")
    msg = msg.merge(splits, left_on="spec", right_on="name", how="left", validate="1:1")
    if msg["split"].isna().any():
        raise ValueError("MassSpecGym spectra without a split")
    missing = sorted((set(train.normalized_smiles) | set(msg.smiles)) - known.keys())
    print(f"Canonicalizing {len(missing):,} structures missing from the existing cleaned identity map", flush=True)
    normalized = normalize_many(missing, processes=len(os.sched_getaffinity(0)))
    known.update({s: x["molecule_key"] if x else None for s, x in normalized.items()})
    train["molecule_key"] = train.normalized_smiles.map(known)
    msg["molecule_key"] = msg.smiles.map(known)
    casmi22 = pd.read_csv(tracked("legacy-pipeline/results/benchmark/casmi2022/molecules.csv"))
    frozen = "legacy-pipeline/benchmark/frozen"
    t1 = json.loads(tracked(f"{frozen}/tier1.json").read_text())["molecules"]
    t2 = json.loads(tracked(f"{frozen}/tier2.json").read_text())["molecules"]
    aliases_t1 = json.loads(tracked(f"{frozen}/alias_keys_t1.json").read_text())
    aliases_t2 = json.loads(tracked(f"{frozen}/alias_keys_t2.json").read_text())
    final_ids = key_lines(tracked(f"{frozen}/final_slice_t1.txt"))
    if not final_ids <= t1.keys():
        raise ValueError("unknown protected final-holdout IDs")
    sets = {
        "competition_train": set(train.molecule_key.dropna()),
        "cleaned_reference": set(combined.molecule_key),
        "massspecgym_any_split": set(msg.molecule_key.dropna()),
        "legacy_tier1_dev": {r["molecule_key"] for mid, r in t1.items() if mid not in final_ids},
        "legacy_tier2": {r["molecule_key"] for r in t2.values()},
        "protected_final_holdout": {t1[mid]["molecule_key"] for mid in final_ids},
        "casmi2022": set(casmi22.metric_key),
        "legacy_benchmark_aliases": key_lines(tracked(f"{frozen}/exclude_alias_keys.txt"))
        | {k for values in aliases_t1.values() for k in values}
        | {k for values in aliases_t2.values() for k in values},
        "protected_final_aliases": {k for mid in final_ids for k in aliases_t1.get(mid, [])},
    }
    for split, group in msg.groupby("split"):
        sets[f"massspecgym_{split}"] = set(group.molecule_key.dropna())
    molecules = challenges.drop_duplicates("molecule_key")[["molecule_key", "normalized_smiles", "formula", "exact_mass"]].copy()
    for label, column in [("challenge_numbers", "challenge"), ("groups", "group"), ("source_inchikey14", "source_inchikey14")]:
        molecules[label] = molecules.molecule_key.map(grouped_values(challenges, "molecule_key", column))
    molecules["n_challenges"] = molecules.molecule_key.map(challenges.groupby("molecule_key").size())
    for label, keys in sets.items():
        molecules[f"in_{label}"] = molecules.molecule_key.isin(keys)
    for label, frame in [("competition_train_sources", train), ("cleaned_reference_sources", combined)]:
        molecules[label] = molecules.molecule_key.map(grouped_values(frame, "molecule_key", "ingest_lib")).fillna("")
    molecules["massspecgym_splits"] = molecules.molecule_key.map(grouped_values(msg, "molecule_key", "split")).fillna("")
    molecules["in_reported_test_mass_range"] = molecules.exact_mass.between(157, 1159)
    molecules["absent_from_train_and_reference"] = ~molecules.molecule_key.isin(sets["competition_train"] | sets["cleaned_reference"])
    audited_union = set.union(*sets.values())
    molecules["absent_from_audited_corpora_and_prior_evaluation"] = ~molecules.molecule_key.isin(audited_union)
    # Source-key matching is a sensitivity check, not a replacement for canonical tautomer identity.
    plain_train = set(train.inchikey14)
    molecules["in_competition_train_by_source_inchikey14"] = molecules.source_inchikey14.map(lambda s: bool(set(s.split(";")) & plain_train))
    cohort_counts = {}
    for label, ch in [("all", challenges), *list(challenges.groupby("group"))]:
        subset = molecules[molecules.molecule_key.isin(ch.molecule_key)]
        cohort_counts[label] = summarize(subset, ch)
        within = subset[subset.in_reported_test_mass_range]
        cohort_counts[f"{label}_mass_157_1159"] = summarize(within, ch[ch.molecule_key.isin(within.molecule_key)])
    print(json.dumps(cohort_counts, indent=2), flush=True)
    print("Hashing input snapshots and writing evidence", flush=True)
    provenance = {name: digest(path) for name, path in inputs.items()}
    provenance.update({f"recovered/{p.name}": digest(p) for p in sorted(data.iterdir()) if p.is_file()})
    provenance["audit_script"] = digest(Path(__file__))
    provenance["clean/chem.py"] = digest(ROOT / "clean/chem.py")
    counts = {"created_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(), "rdkit": rdBase.rdkitVersion,
              "identity_rule": "clean.chem.normalize: largest fragment, no stereochemistry, canonical tautomer InChIKey first block; all CASMI answers single-component and SMILES/InChI agree",
              "input_populations": {name: len(keys) for name, keys in sets.items()},
              "input_rows": {"competition_train": len(train), "cleaned_reference": len(combined), "massspecgym": len(msg)},
              "unresolved_input_structures": {"competition_train": int(train.loc[train.molecule_key.isna(), "normalized_smiles"].nunique()),
                                              "massspecgym": int(msg.loc[msg.molecule_key.isna(), "smiles"].nunique())},
              "solution_checks": {"all_smiles_inchi_keys_agree": True, "multicomponent_answers": 0,
                                  "source_inchikey14_differs_from_canonical_challenges": int((challenges.source_inchikey14 != challenges.molecule_key).sum())},
              "spectra": {"ms1": int((spectra.ms_level == "ms1").sum()), "ms2": int((spectra.ms_level == "ms2").sum()),
                          "ms2_missing_pepmass": int(((spectra.ms_level == "ms2") & spectra.precursor_mz.isna()).sum()),
                          "ms2_summary_peak_count_mismatch_challenges": spectra.loc[spectra.ms2_peak_count_mismatch, "challenge"].tolist(),
                          "ms2_charge_counts": dict(Counter(spectra.loc[spectra.ms_level == "ms2", "charge"])),
                          "zip_crc_and_expected_challenges_passed": True},
              "cohorts": cohort_counts,
              "limits": ["Corpus membership is not proof of a particular fitted checkpoint's training or non-exposure.",
                         "MassSpecGym includes train/val/test; absence does not audit DreaMS pretraining or other model corpora.",
                         "No model predictions, final-holdout scores, candidate-pool lookups or hidden competition tests were read.",
                         "No analogue/scaffold independence claim; no dataset enrollment, preprocessing or mass calibration.",
                         "The 157–1159 Da slice uses answer structure mass; it is descriptive, not a raw-query eligibility decision."]}
    args.out.mkdir(parents=True, exist_ok=False)
    molecules.sort_values("molecule_key").to_csv(args.out / "molecules.csv", index=False)
    challenges.sort_values("challenge").to_csv(args.out / "challenges.csv", index=False)
    spectra.sort_values(["challenge", "ms_level"]).to_csv(args.out / "spectra.csv", index=False)
    (args.out / "summary.json").write_text(json.dumps(counts, indent=2) + "\n")
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
