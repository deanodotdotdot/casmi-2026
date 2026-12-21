"""One raw record -> one row of the target schema, through the seven conversions in a fixed order, with the stage at
which a record is dropped reported back: filters (MS level, activation, ionisation, source rules), structure,
adduct, precursor, peaks. The same function serves every source and train."""
from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np

from clean import adducts as A
from clean import energy as E
from clean import instruments as I
from clean.peaks import clean_peaks, fingerprint
from clean.schema import PPM_LIMIT

STAGES = ["read", "filters", "structure", "adduct", "precursor", "peaks", "final"]


class Context:
    """Per-source state shared by the conversions: the structure cache, the InChIKey lookup, whether intensities are
    relative, and the tallies the report needs."""

    def __init__(self, chem: dict, lookup=None, relative_intensities: bool = False):
        self.chem = chem
        self.lookup = lookup  # InChIKey -> normalised structure dict, or None
        self.relative = relative_intensities
        self.unmapped = Counter()
        self.dropped = Counter()
        self.polarity_conflicts = 0
        self.inferred_adducts = Counter()

    def report(self) -> dict:
        return {"adducts_unmapped": dict(self.unmapped.most_common()), "dropped": dict(self.dropped), "polarity_conflicts": self.polarity_conflicts,
                "adducts_inferred": dict(self.inferred_adducts)}


def _drop(ctx: Context, stage: str, reason: str | None):
    ctx.dropped[stage if reason is None else f"{stage}:{reason}"] += 1
    return None


def convert(rec: dict, src, ctx: Context) -> dict | None:
    """The row for a raw record, or None when a stage drops it (tallied in ctx.dropped)."""
    # 1. filters: tandem spectrum, collisional activation, ESI-type ionisation, the source's own rules
    reason = src.filters(rec) if src.filters else None
    if reason:
        return _drop(ctx, "filters", reason)
    if rec.get("ms_level") not in (None, 2.0):
        return _drop(ctx, "filters", f"ms_level_{int(rec['ms_level'])}")
    if I.activation_excluded(rec.get("activation")):
        return _drop(ctx, "filters", f"activation_{rec['activation'].upper()}")
    if I.ionisation_excluded(rec.get("instrument")):
        return _drop(ctx, "filters", "ionisation")
    # 2. structure
    structure = rec.get("smiles") or rec.get("inchi")
    c = ctx.chem.get(structure) if structure else None
    if c is None and ctx.lookup is not None and rec.get("inchikey"):
        c = ctx.lookup(rec["inchikey"])
    if c is None:
        return _drop(ctx, "structure", None)
    # 3. adduct
    raw_adduct = rec.get("adduct")
    adduct = A.norm_adduct(raw_adduct)
    if adduct is None:
        if raw_adduct and str(raw_adduct).strip():
            ctx.unmapped[str(raw_adduct).strip()] += 1
            return _drop(ctx, "adduct", "unmapped")
        if src.infer_adduct and rec.get("precursor_mz"):
            adduct = A.infer_adduct(c["exact_mass"], rec["precursor_mz"], rec.get("polarity"))
            if adduct:
                ctx.inferred_adducts[adduct] += 1
        if adduct is None:
            return _drop(ctx, "adduct", "missing")
    # 4. precursor
    pm = rec.get("precursor_mz")
    if pm is None or not np.isfinite(pm) or pm <= 0:
        return _drop(ctx, "precursor", "missing")
    ppm = A.ppm_error(pm, c["exact_mass"], adduct)
    if abs(ppm) > PPM_LIMIT:
        return _drop(ctx, "precursor", None)
    # 5. polarity: the adduct's sign is the record's; the source's own field is cross-checked
    mode = A.polarity(adduct)
    if rec.get("polarity") and rec["polarity"] != mode:
        ctx.polarity_conflicts += 1
    # 6. energy
    if "ev" in rec:  # train: the file's values pass through
        ev, units, orig = rec["ev"], rec.get("ce_units") or "unknown", rec.get("ce")
    else:
        ev, units = E.parse(rec.get("ce"), src.energy, pm, A.charge(adduct), rec.get("instrument"))
        orig = str(rec["ce"]).strip() if rec.get("ce") not in (None, "") else None
    # 7. peaks
    pk = rec.get("peaks")
    if pk is None or len(pk) == 0:
        return _drop(ctx, "peaks", "empty")
    res = clean_peaks(pk[:, 0], pk[:, 1], pm)
    if res is None:
        return _drop(ctx, "peaks", "empty_after_cleaning")
    mz, it, n_raw, discarded = res
    if "base_peak" in rec:
        base = rec["base_peak"]
    else:
        base = None if ctx.relative else float(np.nanmax(pk[:, 1]))
    # provenance and quality columns
    inst = src.instrument(rec) if src.instrument else rec.get("instrument")
    cls = I.instrument_class(inst, src.class_hint)
    act, act_flag = I.activation(src.activation_override or rec.get("activation"), cls, inst)
    flags = set(rec.get("flags") or [])
    if src.flags:
        flags.update(src.flags(rec))
    if act_flag:
        flags.add(act_flag)
    if cls in ("QQQ", "ion trap"):
        flags.add("low_resolution")
    if c["n_fragments"] > 1:
        flags.add("salt_desalted")
    if c["formal_charge"] != 0:
        flags.add("charged_structure")
    if c["tautomer_failed"]:
        flags.add("tautomer_failed")
    fp = fingerprint(mz, it)
    okey = hashlib.sha1(f"{c['molecule_key']}|{adduct}|{cls}|{E.bucket(ev)}|{fp}".encode()).hexdigest()[:20]
    return {"ingest_lib": rec["ingest_lib"], "normalized_smiles": c["normalized_smiles"], "inchikey": c["inchikey"], "inchikey14": c["inchikey14"],
            "molecular_formula": c["molecular_formula"], "ionization_mode": mode, "instrument_type": inst, "adduct": adduct,
            "adduct_orig": rec.get("adduct_orig") or (str(raw_adduct).strip() if raw_adduct else None), "precursor_mz": float(pm),
            "precursor_error_ppm": float(ppm), "ms2_mzs": mz, "ms2_normalized_intensities": it, "num_peaks": int(len(mz)),
            "base_peak_intensity": (float(base) if base is not None and np.isfinite(base) else None), "collision_energy_ev": ev,
            "collision_energy_orig": orig, "collision_energy_orig_units": units, "source_id": rec["source_id"], "licence": rec["licence"],
            "instrument_class": cls, "activation": act, "peak_discarded_share": float(discarded), "peak_count_raw": int(n_raw),
            "label_flags": ",".join(sorted(flags)) or None, "molecule_key": c["molecule_key"], "observation_key": okey}


def relative_intensities(records) -> bool:
    """True when every record's base peak is one of the conventional relative maxima (1, 100, 999, 1000)."""
    seen = 0
    for rec in records:
        pk = rec.get("peaks")
        if pk is None or len(pk) == 0:
            continue
        seen += 1
        if not any(abs(float(np.nanmax(pk[:, 1])) - v) < 1e-6 for v in (1.0, 100.0, 999.0, 1000.0)):
            return False
    return seen > 0
