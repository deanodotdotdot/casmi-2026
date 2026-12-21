"""Source-identity overlap for the five proposed datasets plus CASMI 2017, with no old-panel substitution.

This is a pre-enrollment census. It preserves raw-source membership before mass/adduct/label-quality eligibility.
Outputs corpus overlap and pairwise overlap, with separate views excluding protected final identities/aliases.
No model outcomes or training are read/run. Use -I and a new output directory.
"""
from __future__ import annotations

import argparse
import io
import json
import os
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
from clean import readers as readers  # noqa: E402
from clean.chem import normalize_many  # noqa: E402
from clean.instruments import instrument_class  # noqa: E402
from scripts.audit_casmi2017 import digest, key_lines, MSG  # noqa: E402

MONA = ["Vaniya-Fiehn_Natural_Products_Library", "HCD_natural_product_library",
        "Alkaloids_QE_pos", "Alkaloids_QE_neg", "TOF_alkaloids_pos", "TOF_alkaloids_neg"]


def msp_metadata(stream):
    """Stream MSP headers; skip peak lines without allocating or changing spectra."""
    meta = {}
    for raw in stream:
        line = raw.strip()
        if line.lower().startswith(("num peaks", "num_peaks")):
            n = int(re.search(r"\d+", line)[0])
            for _ in range(n):
                if next(stream, None) is None:
                    raise ValueError("truncated MSP")
            yield meta
            meta = {}
        elif ":" in line:
            key, value = line.split(":", 1)
            key, value = key.strip().upper(), value.strip()
            meta[key] = meta[key] + " | " + value if key in meta and key in {"SYNON", "COMMENTS", "COMMENT"} else value


def counts(keys, populations):
    return {"molecules": len(keys), **{name: len(keys & values) for name, values in populations.items()},
            "absent_train_reference_msg": len(keys - populations["competition_train"] - populations["cleaned_reference"] - populations["massspecgym_any_split"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("output already exists")
    inputs, raw, n_raw = {}, [], Counter()

    def tracked(path):
        path = Path(path)
        inputs[str(path)] = path
        return path

    def add(source, fields):
        n_raw[source] += 1
        raw.append({"source": source, "structure": fields.get("smiles") or fields.get("inchi") or "",
                    "inchikey14": (fields.get("inchikey") or "")[:14]})

    print("Reading raw identities for the proposed public natural-product sources", flush=True)
    for name in MONA:
        path = tracked(ROOT / "data/mona_natural_products" / f"MoNA-export-{name}-msp.zip")
        with zipfile.ZipFile(path) as z:
            members = [n for n in z.namelist() if n.endswith(".msp")]
            if len(members) != 1:
                raise ValueError(f"ambiguous MSP member: {path}")
            with z.open(members[0]) as f, io.TextIOWrapper(f) as stream:
                for meta in msp_metadata(stream):
                    add(f"mona:{name}", readers.msp_fields(meta))
    path = tracked(ROOT / "data/massbank_2026.03/MassBank_NISTformat.msp")
    with path.open() as stream:
        for meta in msp_metadata(stream):
            if re.match(r"MSBNK-(EAWAG-E[CD]|MLU-ED)", meta.get("DB#", "")):
                add("massbank_cyanometdb", readers.msp_fields(meta))
    for source, filename in [("boku_flavonoids", "data/boku_flavonoids/in-house_MSMS_library.mgf"),
                             ("tuebingen_natural_products", "data/gnps_small_libraries/TUEBINGEN-NATURAL-PRODUCT-COLLECTION.mgf")]:
        for meta, _ in readers.iter_mgf(readers.read_text(tracked(ROOT / filename))):
            add(source, readers.mgf_fields(meta))
    path = tracked(ROOT / "data/cembio_oxylipins/MSMS_libraries.zip")
    for meta, _ in readers.iter_mgf(readers.read_text(path, "MSMS_libraries/merged_library.mgf")):
        add("cembio_oxylipins", readers.mgf_fields(meta))
    public = pd.DataFrame(raw).drop_duplicates()
    print(f"Read {sum(n_raw.values()):,} public-NP source records; resolving identities", flush=True)
    root = args.input_root.resolve()
    combined = pd.read_parquet(tracked(root / "build/clean/combined.parquet"), columns=["normalized_smiles", "molecule_key", "inchikey14"])
    known_table = combined[["normalized_smiles", "molecule_key"]].drop_duplicates()
    if known_table.normalized_smiles.duplicated().any():
        raise ValueError("ambiguous cleaned identity map")
    known = dict(zip(known_table.normalized_smiles, known_table.molecule_key))
    train = pd.read_parquet(tracked(root / "data/competition/train.parquet"), columns=["normalized_smiles", "inchikey14", "ingest_lib", "instrument_type"])
    msg = pd.read_csv(tracked(root / MSG / "labels.tsv"), sep="\t", usecols=["spec", "smiles"])
    msg = msg.merge(pd.read_csv(tracked(root / MSG / "splits/split.tsv"), sep="\t"), left_on="spec", right_on="name", how="left", validate="1:1")
    if msg["split"].isna().any():
        raise ValueError("missing MassSpecGym split")
    missing = (set(public.structure) | set(train.normalized_smiles) | set(msg.smiles)) - known.keys() - {""}
    print(f"Canonicalizing {len(missing):,} uncached structures", flush=True)
    normalized = normalize_many(missing, processes=len(os.sched_getaffinity(0)))
    known.update({s: x["molecule_key"] if x else None for s, x in normalized.items()})
    train["molecule_key"] = train.normalized_smiles.map(known)
    msg["molecule_key"] = msg.smiles.map(known)
    if train.molecule_key.isna().any() or msg.molecule_key.isna().any():
        raise ValueError("unresolved comparison identity")
    # TIMS supplies InChIKeys only. Resolve only unambiguous exact source-key mappings, never name similarity.
    keymap = pd.concat([combined[["inchikey14", "molecule_key"]], train[["inchikey14", "molecule_key"]]]).drop_duplicates()
    keymap = keymap.groupby("inchikey14").molecule_key.agg(set).to_dict()

    def from_inchikey(key):
        values = keymap.get(key, set())
        return next(iter(values)) if len(values) == 1 else None

    public["molecule_key"] = public.structure.map(known)
    unresolved = public.molecule_key.isna()
    public.loc[unresolved, "molecule_key"] = public.loc[unresolved, "inchikey14"].map(from_inchikey)
    tims = pd.read_parquet(tracked(ROOT / "data/tims_bench_plant/plant_spikein_lib.pq"), columns=["inchikey_2d", "metabolite_name"])
    tims["molecule_key"] = tims.inchikey_2d.str[:14].map(from_inchikey)
    if tims.molecule_key.isna().any():
        raise ValueError(f"unresolved TIMS identities: {tims.loc[tims.molecule_key.isna(), 'inchikey_2d'].unique()}")
    instrument_map = {s: instrument_class(s) for s in train.instrument_type.dropna().unique() if isinstance(s, str)}
    casmi22 = pd.read_csv(tracked(root / "legacy-pipeline/results/benchmark/casmi2022/molecules.csv"))
    casmi17 = pd.read_csv(tracked(ROOT / "results/casmi2017_overlap/20261110_alias_checked/molecules.csv"))
    datasets = {
        "enveda_natural_products": set(train.loc[train.ingest_lib == "enveda-np-examples", "molecule_key"]),
        "timsbench_plant_standards": set(tims.molecule_key),
        "public_natural_products": set(public.molecule_key.dropna()),
        "casmi2022_transfer": set(casmi22.metric_key),
        "gnps_timstof_stress": set(train.loc[train.ingest_lib.eq("gnps") & train.instrument_type.map(instrument_map).eq("timsTOF"), "molecule_key"]),
        "casmi2017": set(casmi17.molecule_key),
    }
    frozen = root / "legacy-pipeline/benchmark/frozen"
    final = key_lines(tracked(frozen / "final_slice_t1.txt"))
    tier1 = json.loads(tracked(frozen / "tier1.json").read_text())["molecules"]
    aliases = json.loads(tracked(frozen / "alias_keys_t1.json").read_text())
    protected = {tier1[mid]["molecule_key"] for mid in final} | {k for mid in final for k in aliases.get(mid, [])}
    populations = {"competition_train": set(train.molecule_key), "cleaned_reference": set(combined.molecule_key),
                   "massspecgym_any_split": set(msg.molecule_key), "protected_final_identities_and_aliases": protected}
    populations.update({f"massspecgym_{s}": set(g.molecule_key) for s, g in msg.groupby("split")})
    eligible = {name: keys - protected for name, keys in datasets.items()}
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "rdkit": rdBase.rdkitVersion,
        "scope": "Raw source populations for exactly the five proposed datasets plus CASMI 2017. Not final enrolled membership; no old benchmark proxy population.",
        "identity_rule": "clean.chem.normalize: largest fragment, no stereochemistry, canonical tautomer InChIKey first block",
        "source_population_counts": {name: counts(keys, populations) for name, keys in datasets.items()},
        "after_protected_exclusion": {name: counts(keys, populations) for name, keys in eligible.items()},
        "pairwise_source_population_overlap": {a: {b: len(ka & kb) for b, kb in datasets.items()} for a, ka in datasets.items()},
        "pairwise_after_protected_exclusion": {a: {b: len(ka & kb) for b, kb in eligible.items()} for a, ka in eligible.items()},
        "public_np_sources": {s: {"raw_records": n_raw[s], "resolved_molecules": int(g.molecule_key.nunique()),
                                   "unresolved_distinct_structure_key_pairs": int(g.molecule_key.isna().sum())}
                              for s, g in public.groupby("source")},
        "public_np_unresolved": public.loc[public.molecule_key.isna(), ["source", "structure", "inchikey14"]].to_dict("records"),
        "tims_raw_records": len(tims), "tims_source_inchikeys": int(tims.inchikey_2d.nunique()),
        "comparison_population_sizes": {name: len(keys) for name, keys in populations.items()},
        "limitations": ["Mass/adduct/label-authentication rules have not yet been applied; these are complete source censuses where identities resolve.",
                        "Public-NP membership is the explicit source list in this script; uncertain/chimeric labels remain visible at census stage.",
                        "CASMI 2022 uses the committed full 497-identity answer census, not the old 392-molecule subset.",
                        "Reference overlap counts the source's own retained records where present; it does not imply an independent reference acquisition.",
                        "Corpus overlap does not establish which molecules trained any particular fitted checkpoint.",
                        "No inference about full model-pretraining exposure, close analogues, structure-database membership, or hidden test overlap."]}
    print(json.dumps(summary["source_population_counts"], indent=2), flush=True)
    print("Unresolved public-NP identities:", summary["public_np_unresolved"], flush=True)
    print("Hashing sources and writing evidence", flush=True)
    provenance = {name: digest(path) for name, path in inputs.items()}
    for name in ["scripts/audit_proposed_datasets.py", "scripts/audit_casmi2017.py", "clean/chem.py", "clean/readers.py", "clean/instruments.py"]:
        provenance[name] = digest(ROOT / name)
    rows = [{"dataset": name, "molecule_key": key, **{p: key in keys for p, keys in populations.items()}}
            for name, members in datasets.items() for key in sorted(members)]
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    pd.DataFrame(rows).to_csv(args.out / "membership.csv", index=False)
    public.to_csv(args.out / "public_np_identity_census.csv", index=False)


if __name__ == "__main__":
    main()
