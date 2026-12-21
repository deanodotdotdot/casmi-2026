"""Phase 0 of the cross-instrument translator (Deep Research Idea #27, payoff (b) only: translate Orbitrap/QTOF
reference spectra into the timsTOF query's space before library matching). Folds 0 to 4 only; no CASMI file is read;
no model is trained; nothing is written outside this folder.

  OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=4 nice -n 10 .venv/bin/python -I \
      pipeline/results/track1a_crossinst_translator/phase0_audit.py

Writes `phase0_audit.json` beside this file. Five parts:

  (a) The pairs: (key, adduct) groups of the cleaned table with a timsTOF spectrum of a training source (`gnps`,
      `enveda-180`) and an Orbitrap or QTOF spectrum, by source and polarity, before and after the training exclusions
      (`crossinst_translator.training_exclusion_keys`); the collision energies on each side; and the similarity between
      the two instruments' spectra of the same key and adduct, with the library rule's own similarity (precursor-
      stripped entropy similarity; `wave_d_s4_t1a`: matched-peak shrinkage at 4; `wave_d_s4_t1a_v2`: and the linear-
      cosine floor of 0.50), on a seeded sample of at most 4 timsTOF x 6 other spectra per group. Beside it, the same
      timsTOF spectrum against another timsTOF spectrum of the same key and adduct (the instrument gap).
  (b) Who could gain (twins, folds 0 to 4): the molecules whose answer's best visible reference is from another
      instrument than the query's and whose answer is not at place 1 today. For the timsTOF queries (Enveda natural
      products, TIMS Bench plant standards) "other" means Orbitrap or QTOF: the references a translator into timsTOF
      space can change. Public natural products' queries are Orbitrap or QTOF; a timsTOF translator cannot touch them,
      so their counts are reported for a general translator only. The same count for answers whose best reference is
      on the query's instrument, as a comparison.
  (c) The oracle: for the molecules of (b) that have real spectra on both sides, a real spectrum of the answer on the
      query's instrument is made visible to the library rule. The only such spectra that the twins hide file holds back
      are the case's own pool acquisitions that are NOT query spectra of the up_to_3 view: the evaluation build hides
      every pool acquisition of a case, not only the query's. A proxy must be the same source record as such an
      acquisition (twin manifest link `same_source_record`), carry no twin link of any kind to a query acquisition of
      the case (so it is neither the query acquisition nor a copy of it), be filed under the answer's key and be on the
      query's instrument class. Two oracles: `add` (the proxies join the visible references) and `replace` (they
      replace the answer's visible Orbitrap/QTOF references). Only the answer's rows change; every wrong candidate keeps
      its value, so the oracle is optimistic. The judge's own kernel (`score_arrangement_on_cube`) scores it, paired
      against the same rule without the oracle. An `ideal` ceiling sets the answer's library value to 1.0 for every
      molecule of (b): the most any change of the answer's references could give.
  (d) The harm side in noref (the answer has no reference at all, so every promotion is wrong): the wrong promotions
      today by the instrument of their best reference, and the wrong candidates whose Orbitrap/QTOF similarity sits
      within delta of the cutoff (a translator that sharpens references by delta could promote them).
  (e) What the repository's records say about the hidden test's references (quoted, with paths).

THE STOP RULE (written before the first run; the coordinator's rule, applied to the primary reading):
  - primary reading: the library rule of `wave_d_s4_t1a` (the judge baseline the brief names) on the molecules of
    np_0_4 a timsTOF translator can change (timsTOF queries: Enveda natural products and TIMS Bench plant standards,
    folds 0 to 4), twins; the slice it is scaled to is np_0_4 (1,029 molecules).
  - STOP if the population of (b) holds fewer than 15 molecules;
  - or STOP if the oracle `add`, scaled to np_0_4, is under +0.003. Scaled = (mean paired change in reciprocal rank
    over the covered molecules) x (population of (b)) / 1,029. When fewer than 3 molecules are covered the oracle
    cannot be scaled, and the rule reads the `ideal` ceiling in its place (STOP if it is under +0.003);
  - or STOP if the `ideal` ceiling itself, on np_0_4, is under +0.003 (no translator can pass a bound it cannot reach).
  The secondary readings (the `wave_d_s4_t1a_v2` rule; Public natural products for a general translator) are reported
  and do not enter the rule.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "4")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline import config as CFG  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys  # noqa: E402
from pipeline.isomer_rank import crossinst_translator as CT  # noqa: E402
from pipeline.isomer_rank import library_match as LM  # noqa: E402
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR, fragment_pair_cosines  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra, resolve  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_JSON = HERE / "phase0_audit.json"
FOLDS = ("0", "1", "2", "3", "4")
NP_DS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
TIMS_DS = ("enveda_natural_products", "timsbench_plant_standards")
PRIMARY, SECONDARY = "wave_d_s4_t1a", "wave_d_s4_t1a_v2"
MIN_POPULATION, MIN_SCALED_ORACLE, MIN_COVERED = 15, 0.003, 3
N_TIMS_SAMPLE, N_OTHER_SAMPLE, MAX_GROUPS_SIM = 4, 6, 60000
SEED = 0
CLASSES = ("timsTOF", "Orbitrap", "QTOF")  # "rest": QQQ, ion trap, unknown
DELTAS = (0.02, 0.05, 0.10)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def q(x) -> dict:
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"n": 0}
    return {"n": int(len(x)), "median": round(float(np.median(x)), 4), "q25": round(float(np.quantile(x, 0.25)), 4),
            "q75": round(float(np.quantile(x, 0.75)), 4), "share_ge_0.75": round(float(np.mean(x >= 0.75)), 4)}


def family(src: str) -> str:
    s = str(src)
    if s.startswith("gnps_reframe_orbitrap"):
        return "gnps_reframe_orbitrap"
    if s == "multims2":
        return "multims2"
    if s == "pluskal_ms2":
        return "msnlib(pluskal_ms2)"
    if s in ("gnps", "gnps_library") or s.startswith("gnps_small"):
        return "gnps"
    if s.startswith("massbank"):
        return "massbank"
    if s.startswith("mona"):
        return "mona"
    if s in ("riken", "spectraverse", "msdial"):
        return s
    return "other"


def polarity(adduct: str) -> str:
    a = str(adduct).strip()
    return "pos" if a.endswith("+") else ("neg" if a.endswith("-") else "unknown")


# ---------------------------------------------------------------------------------------------------------------- (a)
def part_a(table: pd.DataFrame, ref: Reference, excl: dict) -> dict:
    out: dict = {}
    g = CT.pair_groups(table, excl["banned"], excl["gnps_timstof_stress"])
    t = table
    is_tims_train = (t.instrument_class == "timsTOF") & t.ingest_lib.isin(CT.TIMSTOF_TRAIN_SOURCES)
    is_other = t.instrument_class.isin(CT.SOURCE_INSTRUMENTS)
    # the evaluation timsTOF libraries, counted apart (their keys are all banned)
    ev = t[(t.instrument_class == "timsTOF") & t.ingest_lib.isin(CT.EVAL_TIMSTOF_SOURCES)]
    ev_pairs = ev[["molecule_key", "adduct"]].drop_duplicates().merge(t[is_other][["molecule_key", "adduct"]].drop_duplicates())
    out["evaluation_timstof_sources_pairs"] = {"pairs": int(len(ev_pairs)), "pairs_with_a_banned_key": int(ev_pairs.molecule_key.isin(excl["banned"]).sum())}

    g["polarity"] = g.adduct.map(polarity)
    subsets = {"all": np.ones(len(g), bool), "after_exclusions": ~g.banned.to_numpy(),
               "after_exclusions_without_gnps_stress": (~g.banned & ~g.gnps_stress).to_numpy()}
    counts = {}
    for name, m in subsets.items():
        gg = g[m]
        counts[name] = {"pairs": int(len(gg)), "keys": int(gg.key.nunique()),
                        "by_polarity": gg.polarity.value_counts().to_dict(),
                        "by_timstof_source": gg.timstof_sources.value_counts().to_dict(),
                        "with_orbitrap": int((gg.n_orbitrap > 0).sum()), "with_qtof": int((gg.n_qtof > 0).sum()),
                        "by_adduct_top": gg.adduct.value_counts().head(8).to_dict(),
                        "timstof_spectra": int(gg.n_timstof.sum()), "orbitrap_spectra": int(gg.n_orbitrap.sum()), "qtof_spectra": int(gg.n_qtof.sum())}
    out["pairs"] = counts
    out["excluded_pairs"] = {"banned_np_or_held_out": int(g.banned.sum()), "gnps_stress_not_banned": int((g.gnps_stress & ~g.banned).sum())}

    # rows of the pair groups, with the source family of the other side
    rows = t[is_tims_train | is_other].merge(g[["key", "adduct", "banned", "gnps_stress"]].rename(columns={"key": "molecule_key"}),
                                             on=["molecule_key", "adduct"], how="inner")
    rows["side"] = np.where(rows.instrument_class == "timsTOF", "timsTOF", "other")
    rows["family"] = rows.ingest_lib.map(family)
    fam = rows[rows.side == "other"].groupby(["molecule_key", "adduct"]).family.agg(lambda s: sorted(set(s)))
    gi = g.set_index(["key", "adduct"])
    by_family: dict = {}
    for name, col in (("all", None), ("after_exclusions", "banned")):
        f = fam if col is None else fam[~gi.loc[fam.index, col].to_numpy()]
        ex = f.explode()
        tsrc = gi.loc[ex.index, "timstof_sources"].to_numpy()
        pol = np.array([polarity(a) for _, a in ex.index])
        by_family[name] = (pd.DataFrame({"family": ex.to_numpy(), "timstof": tsrc, "pol": pol})
                           .groupby(["family", "timstof", "pol"]).size().rename("pairs").reset_index().to_dict("records"))
    out["pairs_by_other_family"] = by_family

    # collision energies on each side (after exclusions)
    ra = rows[~rows.banned]
    ce = {}
    for side, grp in ra.groupby("side"):
        miss = grp.collision_energy_orig.isna() | grp.collision_energy_orig.astype(str).str.strip().isin(["", "None", "nan"])
        ce[side] = {"spectra": int(len(grp)), "energy_missing_share": round(float(miss.mean()), 4),
                    "top_values": grp.collision_energy_orig.astype(str).value_counts().head(10).to_dict(),
                    "by_source_top": {s: gs.collision_energy_orig.astype(str).value_counts().head(5).to_dict()
                                      for s, gs in grp.groupby(grp.ingest_lib if side == "timsTOF" else grp.family) if len(gs) >= 200}}
    out["collision_energies_after_exclusions"] = ce

    # similarity sample
    rng = np.random.default_rng(SEED)
    gsel = g.sample(n=min(MAX_GROUPS_SIM, len(g)), random_state=SEED) if len(g) > MAX_GROUPS_SIM else g
    rs = rows.merge(gsel[["key", "adduct"]].rename(columns={"key": "molecule_key"}), on=["molecule_key", "adduct"])
    rs = rs[rs.ref_row >= 0].copy()
    rs["r"] = rng.random(len(rs))
    rs["rk"] = rs.groupby(["molecule_key", "adduct", "side"]).r.rank(method="first")
    rs = rs[((rs.side == "timsTOF") & (rs.rk <= N_TIMS_SAMPLE)) | ((rs.side == "other") & (rs.rk <= N_OTHER_SAMPLE))]
    # extra timsTOF spectra for the same-instrument comparison (up to 4 more per group)
    rt_all = rows.merge(gsel[["key", "adduct"]].rename(columns={"key": "molecule_key"}), on=["molecule_key", "adduct"])
    rt_all = rt_all[(rt_all.side == "timsTOF") & (rt_all.ref_row >= 0)].copy()
    rt_all["r"] = rng.random(len(rt_all))
    rt_all = rt_all[rt_all.groupby(["molecule_key", "adduct"]).r.rank(method="first") <= 2 * N_TIMS_SAMPLE]
    tq = rs[rs.side == "timsTOF"][["molecule_key", "adduct", "ref_row", "ingest_lib"]]
    to = rs[rs.side == "other"][["molecule_key", "adduct", "ref_row", "instrument_class", "family", "banned", "gnps_stress"]]
    pr = tq.merge(to, on=["molecule_key", "adduct"], suffixes=("_t", "_o"))
    tt = tq.merge(rt_all[["molecule_key", "adduct", "ref_row", "observation_key"]], on=["molecule_key", "adduct"], suffixes=("_t", "_u"))
    tt = tt[tt.ref_row_t != tt.ref_row_u]
    log(f"(a) similarity: {len(gsel):,} groups sampled, {len(pr):,} timsTOF-other pairs, {len(tt):,} timsTOF-timsTOF pairs")

    def sims(qr, rr, mm, mlc):
        return LM._pair_metric(np.asarray(qr, np.int64), np.asarray(rr, np.int64), ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts,
                               ref.spectrum_precursor_mz, ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
                               "entropy", BELOW_PRECURSOR, False, mm, min_linear_cosine=mlc)

    pr["entropy_raw"] = sims(pr.ref_row_t, pr.ref_row_o, 1, 0.0)
    pr["rule_t1a"] = sims(pr.ref_row_t, pr.ref_row_o, 4, 0.0)
    pr["rule_v2"] = sims(pr.ref_row_t, pr.ref_row_o, 4, 0.5)
    pr["fragment_cosine"] = fragment_pair_cosines(pr.ref_row_t.to_numpy(np.int64), pr.ref_row_o.to_numpy(np.int64), ref.peak_mz, ref.peak_intensity,
                                                  ref.spectrum_peak_starts, ref.spectrum_precursor_mz, ref.peak_mz, ref.peak_intensity,
                                                  ref.spectrum_peak_starts, ref.spectrum_precursor_mz, 0.01, BELOW_PRECURSOR, False)
    tt["rule_t1a"] = sims(tt.ref_row_t, tt.ref_row_u, 4, 0.0) if len(tt) else []
    pr["polarity"] = pr.adduct.map(polarity)
    pr["adduct_grp"] = np.where(pr.adduct.isin(["[M+H]+", "[M+Na]+", "[M-H]-", "[M+NH4]+"]), pr.adduct, "other")

    metrics = ("fragment_cosine", "entropy_raw", "rule_t1a", "rule_v2")
    best = pr.groupby(["molecule_key", "adduct", "ref_row_t"]).agg(
        **{m: (m, "max") for m in metrics}, polarity=("polarity", "first"), adduct_grp=("adduct_grp", "first"),
        timstof_source=("ingest_lib", "first"), banned=("banned", "first"), gnps_stress=("gnps_stress", "first")).reset_index()

    def summ(df):
        return {m: q(df[m]) for m in metrics}

    sim = {"definition": "per pair: a timsTOF spectrum against an Orbitrap or QTOF spectrum of the same key and adduct; "
                         "best_other: per timsTOF spectrum, the maximum over the group's other-instrument spectra (what the rule sees)",
           "groups_sampled": int(len(gsel)), "all_pairs": summ(pr), "best_other_per_timstof_spectrum": summ(best)}
    for col in ("instrument_class", "family", "polarity", "adduct_grp"):
        sim[f"all_pairs_by_{col}"] = {k: summ(v) for k, v in pr.groupby(col) if len(v) >= 50}
    for col in ("polarity", "adduct_grp", "timstof_source"):
        sim[f"best_other_by_{col}"] = {k: summ(v) for k, v in best.groupby(col) if len(v) >= 50}
    sim["best_other_after_exclusions"] = summ(best[~best.banned])
    sim["best_other_after_exclusions_without_gnps_stress"] = summ(best[~best.banned & ~best.gnps_stress])
    # instrument gap on the same timsTOF spectrum: best other timsTOF spectrum vs best Orbitrap/QTOF spectrum
    if len(tt):
        bt = tt.groupby(["molecule_key", "adduct", "ref_row_t"]).rule_t1a.max().rename("best_timstof")
        gap = best.set_index(["molecule_key", "adduct", "ref_row_t"])[["rule_t1a"]].join(bt, how="inner")
        d = gap.best_timstof - gap.rule_t1a
        sim["instrument_gap_rule_t1a"] = {"timstof_spectra": int(len(gap)), "best_timstof": q(gap.best_timstof), "best_other": q(gap.rule_t1a),
                                          "gap_best_timstof_minus_best_other": {"median": round(float(d.median()), 4),
                                                                                "q25": round(float(d.quantile(0.25)), 4), "q75": round(float(d.quantile(0.75)), 4),
                                                                                "share_gap_gt_0": round(float((d > 0).mean()), 4)}}
    out["similarity"] = sim
    return out


# ---------------------------------------------------------------------------------------------------------------- (b-d)
class DS:
    """One development dataset as the judge's kernel sees it: rows in base order, molecules sorted."""

    def __init__(self, ds: str, base: pd.DataFrame, molecules: pd.DataFrame, ref: Reference):
        self.ds = ds
        self.sub = base[base.dataset.astype(str) == ds]
        self.mols = sorted(self.sub.molecule_id.astype(str).unique().tolist())
        self.pos = {m: i for i, m in enumerate(self.mols)}
        self.mol_arr = self.sub.molecule_id.astype(str).map(self.pos).to_numpy(np.int64)
        self.run = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        self.spec = read_spectra(resolve(self.run / "spectra"), self.mols)
        self.key_index = ref.key_index(self.sub.key.astype(str).tolist())
        self.e180 = self.sub.e180_mask.to_numpy(bool)
        self.is_ans = self.sub.is_answer.to_numpy(bool)
        meta = molecules.set_index(molecules.molecule_id.astype(str))
        self.fold = np.array([str(meta.at[m, "fold"]) for m in self.mols])
        self.in04 = np.isin(self.fold, FOLDS)
        qs = pq.read_table(resolve(self.run / "spectra"), columns=["molecule_id", "instrument_type", "spectrum_id", "collision_energy_orig", "adduct"]).to_pandas()
        self.qspec = qs[qs.molecule_id.astype(str).isin(self.pos)]
        self.qclass = {m: set(g.instrument_type.astype(str)) for m, g in self.qspec.groupby("molecule_id")}
        self.hidden = {mode: LM.read_hide(self.run / f"hide_{mode}.parquet", self.mols, ref)[0] for mode in ("twins", "noref")}
        self.ans_rows = np.flatnonzero(self.is_ans)


def rule_lib(cfg, d: DS, ref: Reference, rows: np.ndarray, hidden: np.ndarray, visible: np.ndarray | None = None):
    """The profile's library similarity and effective cutoff for the given rows (production code)."""
    min_m = int(cfg.library_min_matched)
    pcm = np.where(d.e180[rows], max(int(cfg.e180_high_gate_min_matched), min_m), min_m).astype(np.int64)
    lib, _, _, _ = LM.library_matches(
        ref, d.mol_arr[rows], d.key_index[rows], d.spec, hidden, log=lambda *a: None, visible=visible, metric=str(cfg.library_metric),
        cross_adduct=bool(cfg.library_cross_adduct), below_precursor=BELOW_PRECURSOR, min_matched_peaks=min_m, adduct_floor=float(cfg.lib_floor),
        per_candidate_min_matched=pcm, polarity_blend=float(cfg.library_polarity_blend), min_linear_cosine=float(cfg.library_min_linear_cosine))
    eff = LM.effective_library_cutoff(float(cfg.library_cutoff), d.mol_arr[rows], d.spec, e180_mask=d.e180[rows],
                                      e180_high_gate_cutoff=float(cfg.e180_high_gate_cutoff), light_cutoff=cfg.library_light_cutoff,
                                      light_precursor_mz=float(cfg.library_light_precursor_mz))
    return lib, eff


def per_mol_max(d: DS, rows: np.ndarray, vals: np.ndarray) -> np.ndarray:
    out = np.full(len(d.mols), np.nan)
    v = np.where(np.isfinite(vals), vals, -np.inf)
    tmp = np.full(len(d.mols), -np.inf)
    np.maximum.at(tmp, d.mol_arr[rows], v)
    out[np.isfinite(tmp)] = tmp[np.isfinite(tmp)]
    return out


def proxies(d: DS, ref: Reference, ref_of_table_row: np.ndarray, inst_ref: np.ndarray) -> tuple[dict, dict]:
    """Per molecule position: the reference rows that may stand in for a perfect translation (see (c) above)."""
    ent = catalog.entry(d.ds)
    acq = pd.read_parquet(ent["acquisitions"], columns=["case_id", "acquisition_id", "spectrum_id"])
    tw = pd.read_parquet(Path(ent["dir"]) / "manifests" / "acquisition_twins.parquet", columns=["acquisition_id", "case_id", "library_row", "link"])
    tw = tw[tw.case_id.astype(str).isin(d.pos)].copy()
    tw["ref_row"] = ref_of_table_row[tw.library_row.to_numpy(np.int64)]
    qacq = set(acq[acq.spectrum_id.isin(set(d.qspec.spectrum_id))].acquisition_id)
    linked_q = tw[tw.acquisition_id.isin(qacq)].groupby("case_id").ref_row.agg(set).to_dict()
    ans_keys = {}
    for r in d.ans_rows:
        ans_keys.setdefault(int(d.mol_arr[r]), set()).add(int(d.key_index[r]))
    out: dict[int, np.ndarray] = {}
    info = {"pool_acquisitions": int(acq.case_id.astype(str).isin(d.pos).sum()), "query_acquisitions": int(len(qacq)),
            "twin_links": int(len(tw)), "cases_with_a_proxy": 0, "proxy_rows": 0, "proxy_rows_not_in_hide_twins": 0}
    hid = set(d.hidden["twins"].tolist())
    cand = tw[(tw.link == "same_source_record") & ~tw.acquisition_id.isin(qacq) & (tw.ref_row >= 0)]
    for cid, g in cand.groupby("case_id"):
        m = d.pos[str(cid)]
        rows = set(g.ref_row.astype(int)) - linked_q.get(cid, set())
        keys = ans_keys.get(m, set())
        cls = d.qclass.get(str(cid), set())
        rows = sorted(r for r in rows if int(ref.spectrum_key[r]) in keys and inst_ref[r] in cls)
        if rows:
            out[m] = np.asarray(rows, np.int64)
            info["cases_with_a_proxy"] += 1
            info["proxy_rows"] += len(rows)
            info["proxy_rows_not_in_hide_twins"] += sum(1 for r in rows if m * ref.n + r not in hid)
    return out, info


def main() -> None:
    t0 = time.time()
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    cols = ["molecule_key", "adduct", "instrument_class", "ingest_lib", "collision_energy_orig", "observation_key"]
    table = pq.read_table(INPUTS / "clean" / "combined.parquet", columns=cols).to_pandas()
    ref_of_table_row = ref.spectra_of_observation_keys(table.observation_key.tolist())
    table["ref_row"] = ref_of_table_row
    inst_ref = np.full(ref.n, "unmapped", object)
    ok = ref_of_table_row >= 0
    inst_ref[ref_of_table_row[ok]] = table.instrument_class.to_numpy(object)[ok]
    log(f"table {len(table):,} rows, {int(ok.sum()):,} mapped to reference rows")

    excl = CT.training_exclusion_keys(ROOT)
    out: dict = {"what": "Phase 0 audit of the cross-instrument translator (Deep Research Idea #27, payoff (b))", "folds": list(FOLDS),
                 "casmi_files_read": 0, "primary_rule": PRIMARY, "secondary_rule": SECONDARY,
                 "stop_rule": {"min_population": MIN_POPULATION, "min_scaled_oracle_np_0_4": MIN_SCALED_ORACLE, "min_covered_to_scale": MIN_COVERED}}

    # leakage audit of the training-pair pool
    banned_all, banned_stats = collect_banned_keys(ROOT)
    np_keys_cube = set()
    base = pd.read_parquet(INPUTS / "dev04_cube" / "base_candidates.parquet", columns=["dataset", "molecule_id", "key", "is_answer"])
    for ds in NP_DS:
        np_keys_cube |= set(base[(base.dataset == ds) & base.is_answer].key.astype(str))
    out["leakage_audit"] = {
        "exclusion_stats": excl["stats"],
        "collect_banned_keys_default_stats": banned_stats,
        "collect_banned_keys_default_covers_gnps_stress": bool(excl["gnps_timstof_stress"] <= set(banned_all)),
        "np_cube_answer_keys": len(np_keys_cube),
        "np_cube_answer_keys_not_banned": len(np_keys_cube - excl["banned"]),
        "held_out_keys_not_banned": len(set(excl["held_out_and_frozen"]) - excl["banned"]),
        "keys_banned_by_default_list_but_not_here": len((set(banned_all) - excl["banned"]) - excl["gnps_timstof_stress"]),
    }
    log("leakage audit:", json.dumps({k: v for k, v in out["leakage_audit"].items() if k != "exclusion_stats"}, default=str)[:600])

    # ---------------- (a)
    out["a_pairs"] = part_a(table, ref, excl)
    pa_ = out["a_pairs"]["pairs"]
    log("(a) pairs:", {k: v["pairs"] for k, v in pa_.items()})
    after_g = CT.pair_groups(table, excl["banned"], excl["gnps_timstof_stress"])
    after_g = after_g[~after_g.banned]
    out["leakage_audit"]["pairs_after_exclusions_with_a_banned_key"] = int(after_g.key.isin(excl["banned"]).sum())
    out["leakage_audit"]["pairs_after_exclusions_with_an_np_cube_answer_key"] = int(after_g.key.isin(np_keys_cube).sum())
    del table

    # ---------------- (b), (c), (d)
    cdir = DC.resolve_cube_dir(INPUTS / "dev04_cube")
    spec_t1a = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cdir)
    _, molecules, base, channels = DC.load_cube(cdir, channels=J.needed_channels_for_spec(spec_t1a))
    cfgs = {PRIMARY: CFG.PipelineConfig.from_profile(PRIMARY), SECONDARY: CFG.PipelineConfig.from_profile(SECONDARY)}
    dss = {ds: DS(ds, base, molecules, ref) for ds in NP_DS}
    lib_ch = channels["lib_t1a"]
    # the judge kernel reads channels by position in base; base carries a 0..n-1 index, so labels are positions
    assert isinstance(base.index, pd.RangeIndex) and base.index.start == 0 and base.index.step == 1 and len(lib_ch) == len(base)

    # parity: production library_matches with the t1a profile == the cube's lib_t1a channel (both modes, all NP rows)
    parity = {}
    for ds, d in dss.items():
        rows = np.arange(len(d.sub))
        for mode in ("twins", "noref"):
            lib, _ = rule_lib(cfgs[PRIMARY], d, ref, rows, d.hidden[mode])
            chv = lib_ch[f"lib_{mode}_t1a"].to_numpy(np.float64)[d.sub.index.to_numpy()]
            nan_mismatch = np.isnan(lib) != np.isnan(chv)
            fin = ~np.isnan(lib) & ~np.isnan(chv)
            ad = np.abs(lib[fin] - chv[fin])
            # the channel is stored as float32: differences up to about 6e-8 are its rounding
            parity[f"{ds}:{mode}"] = {"rows": int(len(rows)), "nan_mismatch": int(nan_mismatch.sum()), "rows_differ_gt_1e-6": int((ad > 1e-6).sum()),
                                      "max_abs_difference": float(ad.max()) if len(ad) else 0.0}
    out["parity_lib_t1a_channel"] = parity
    log("parity with the cube's lib_t1a channel:", parity)

    # places today (judge kernel)
    def places(spec, hook=None):
        pm = J.score_arrangement_on_cube(molecules, base, channels, spec, tier="dev04", modes=("noref", "twins"), hook=hook, cube_dir=cdir)
        return pm.set_index(pm.molecule_id.astype(str))
    pm_base = {PRIMARY: places(spec_t1a), SECONDARY: places(spec_t1a, apply_t1a_v2_library)}
    frozen = pd.read_parquet(cdir / "baselines" / "wave_d_s4_t1a_per_mol.parquet")
    frozen = frozen.set_index(frozen.molecule_id.astype(str))
    fz = frozen.reindex(pm_base[PRIMARY].index)
    out["parity_frozen_t1a_places"] = {mode: int(((fz[f"place_{mode}"].fillna(-1) != pm_base[PRIMARY][f"place_{mode}"].fillna(-1))).sum()) for mode in ("noref", "twins")}
    log("parity with the frozen wave_d_s4_t1a places (molecules that differ):", out["parity_frozen_t1a_places"])

    T = inst_ref == "timsTOF"
    O = inst_ref == "Orbitrap"
    Q = inst_ref == "QTOF"
    OQ = O | Q
    masks = {"T": T, "O": O, "Q": Q, "OQ": OQ, "notT": ~T, "notO": ~O, "notQ": ~Q, "notOQ": ~OQ, "rest": ~(T | OQ)}

    b_out, c_out, d_out = {}, {}, {}
    oracle_libs: dict = {}  # (rule, variant) -> {base index: lib}
    for rule, cfg in cfgs.items():
        b_rule, pops = {}, {}
        for ds, d in dss.items():
            ar = d.ans_rows
            hid = d.hidden["twins"]
            lib_all, eff = rule_lib(cfg, d, ref, ar, hid)
            lv = {k: rule_lib(cfg, d, ref, ar, hid, visible=m)[0] for k, m in masks.items()}
            M = {k: per_mol_max(d, ar, v) for k, v in lv.items()}
            M_all = per_mol_max(d, ar, lib_all)
            eff_m = np.full(len(d.mols), np.inf)
            np.minimum.at(eff_m, d.mol_arr[ar], eff)  # the lowest cutoff over the molecule's answer rows (for the record)
            eff_m[~np.isfinite(eff_m)] = np.nan
            prom_m = np.zeros(len(d.mols), bool)
            prom_m[d.mol_arr[ar][np.nan_to_num(lib_all, nan=-1) >= eff]] = True
            place = pm_base[rule].reindex(d.mols)["place_twins"].to_numpy(np.float64)
            rr = pm_base[rule].reindex(d.mols)["rr_twins"].to_numpy(np.float64)
            not_first = ~(place == 1)
            tims = ds in TIMS_DS
            if tims:
                same, other_tr, other_any = M["T"], M["OQ"], M["notT"]
            else:
                same = np.full(len(d.mols), np.nan)
                other_any = np.full(len(d.mols), np.nan)
                for i, m in enumerate(d.mols):
                    c = d.qclass.get(m, set())
                    key = "OQ" if c >= {"Orbitrap", "QTOF"} else ("O" if c == {"Orbitrap"} else ("Q" if c == {"QTOF"} else None))
                    if key is not None:
                        same[i] = M[key][i]
                        other_any[i] = M["not" + key][i]
                other_tr = other_any  # a general translator into the query's space
            has_other = np.isfinite(other_tr)
            best_other = has_other & (~np.isfinite(same) | (np.nan_to_num(other_tr, nan=-1) > np.nan_to_num(same, nan=-1)))
            best_same = np.isfinite(same) & ~best_other
            P = d.in04 & best_other & not_first
            S = d.in04 & best_same & not_first
            noref_vis = d.in04 & ~np.isfinite(M_all) & not_first
            promoted = prom_m

            def buckets(mask):
                p = place[mask]
                return {"molecules": int(mask.sum()), "answer_promoted_not_first": int((mask & promoted).sum()),
                        "answer_not_promoted": int((mask & ~promoted).sum()),
                        "place_2_5": int(np.sum((p >= 2) & (p <= 5))), "place_6_25": int(np.sum((p >= 6) & (p <= 25))),
                        "outside_25": int(np.sum(~np.isfinite(p) | (p > 25))),
                        "lost_reciprocal_rank": round(float(np.sum(1 - np.nan_to_num(rr[mask]))), 4)}
            best_cls = []
            for i in range(len(d.mols)):
                vals = {c: M[k][i] for c, k in (("timsTOF", "T"), ("Orbitrap", "O"), ("QTOF", "Q"), ("rest", "rest"))}
                fin = {c: v for c, v in vals.items() if np.isfinite(v)}
                best_cls.append(max(fin, key=fin.get) if fin else "none")
            best_cls = np.array(best_cls)
            b_rule[ds] = {
                "query_instrument": "timsTOF" if tims else "Orbitrap/QTOF (a timsTOF translator cannot change these; general-translator view)",
                "molecules_0_4": int(d.in04.sum()),
                "answers_with_a_visible_reference": int((d.in04 & np.isfinite(M_all)).sum()),
                "answers_with_a_visible_same_instrument_reference": int((d.in04 & np.isfinite(same)).sum()),
                "answers_with_a_visible_translatable_reference": int((d.in04 & has_other).sum()),
                "answers_best_reference_other_instrument": int((d.in04 & best_other).sum()),
                "answers_best_reference_same_instrument": int((d.in04 & best_same).sum()),
                "best_visible_reference_class": pd.Series(best_cls[d.in04]).value_counts().to_dict(),
                "not_at_place_1": int((d.in04 & not_first).sum()),
                "population_b_best_other_not_first": buckets(P),
                "comparison_best_same_not_first": buckets(S),
                "no_visible_reference_not_first": int(noref_vis.sum()),
                "population_b_molecules": [{"molecule_id": d.mols[i], "fold": d.fold[i], "place": None if not np.isfinite(place[i]) else int(place[i]),
                                            "lib_all": None if not np.isfinite(M_all[i]) else round(float(M_all[i]), 4),
                                            "lib_same": None if not np.isfinite(same[i]) else round(float(same[i]), 4),
                                            "lib_other": None if not np.isfinite(other_tr[i]) else round(float(other_tr[i]), 4),
                                            "cutoff": None if not np.isfinite(eff_m[i]) else round(float(eff_m[i]), 3),
                                            "best_class": str(best_cls[i])} for i in np.flatnonzero(P)] if tims else None,
            }
            pops[ds] = (P, d, other_tr, same, M_all)
        b_out[rule] = b_rule

        # ---------------- (c) the oracle
        c_rule = {}
        for ds, (P, d, other_tr, same, M_all) in pops.items():
            prox, pinfo = proxies(d, ref, ref_of_table_row, inst_ref)
            hid = d.hidden["twins"]
            pm_set = [m for m in np.flatnonzero(P) if m in prox]
            unhide = np.concatenate([m * ref.n + prox[m] for m in pm_set]) if pm_set else np.zeros(0, np.int64)
            hid_add = np.setdiff1d(hid, unhide)
            ar = d.ans_rows
            ar_p = ar[P[d.mol_arr[ar]]]
            is_proxy = np.zeros(ref.n, bool)
            for m in pm_set:
                is_proxy[prox[m]] = True
            lib_add, _ = rule_lib(cfg, d, ref, ar_p, hid_add)
            lib_px, _ = rule_lib(cfg, d, ref, ar_p, hid_add, visible=is_proxy)
            covered_m = per_mol_max(d, ar_p, lib_px)
            C = np.isfinite(covered_m) & P
            # replace: the answer's visible Orbitrap/QTOF (or, general view, other-class) references hidden for the covered molecules
            extra = []
            cls_rm = OQ if ds in TIMS_DS else None
            for m in np.flatnonzero(C):
                keys = sorted({int(d.key_index[r]) for r in ar if d.mol_arr[r] == m and d.key_index[r] >= 0})
                rs = ref.spectra_of_keys(np.asarray(keys, np.int64))
                if cls_rm is not None:
                    rs = rs[cls_rm[rs]]
                else:
                    c = d.qclass.get(d.mols[m], set())
                    rs = rs[~np.isin(inst_ref[rs], list(c))]
                extra.append(m * ref.n + rs)
            hid_rep = np.union1d(hid_add, np.concatenate(extra)) if extra else hid_add
            lib_rep, _ = rule_lib(cfg, d, ref, ar_p, hid_rep)
            cov_rows = C[d.mol_arr[ar_p]]
            idx = d.sub.index.to_numpy()[ar_p]
            oracle_libs.setdefault((rule, "add"), {}).update({int(i): float(v) for i, v, c in zip(idx, lib_add, cov_rows) if c})
            oracle_libs.setdefault((rule, "replace"), {}).update({int(i): float(v) for i, v, c in zip(idx, lib_rep, cov_rows) if c})
            pmask = P[d.mol_arr[ar]]
            oracle_libs.setdefault((rule, "ideal"), {}).update({int(i): 1.0 for i in d.sub.index.to_numpy()[ar[pmask]]})
            # energies of the proxies against the queries, for the covered molecules
            en = []
            for m in np.flatnonzero(C)[:40]:
                qe = sorted(set(d.qspec[d.qspec.molecule_id == d.mols[m]].collision_energy_orig.astype(str)))
                en.append({"molecule_id": d.mols[m], "query_energies": qe, "proxies": int(len(prox[m])),
                           "lib_other": round(float(other_tr[m]), 4), "lib_same": None if not np.isfinite(same[m]) else round(float(same[m]), 4),
                           "lib_proxy": round(float(covered_m[m]), 4)})
            c_rule[ds] = {"proxy_construction": pinfo, "population_b": int(P.sum()), "population_b_with_a_proxy_row": int(len(pm_set)),
                          "covered": int(C.sum()), "covered_molecules": en,
                          "uplift_lib_proxy_minus_lib_other": q((covered_m - other_tr)[C])}
        c_out[rule] = c_rule

    # judge-kernel readings of the oracles (twins only; answer rows of covered molecules replaced; everything else the rule's own)
    def make_hook(rule, variant):
        tab = oracle_libs.get((rule, variant), {})

        def hook(ds, ctx):
            if rule == SECONDARY:
                tot, lib, cut = apply_t1a_v2_library(ds, ctx)
            else:
                tot, lib, cut = ctx["tot"], ctx["lib_sim"], ctx["lib_cut"]
            if ctx["mode"] != "twins" or lib is None:
                return tot, lib, cut
            lib = np.array(lib, np.float64, copy=True)
            ix = ctx["candidates"].index.to_numpy()
            for j, bi in enumerate(ix):
                v = tab.get(int(bi))
                if v is not None:
                    lib[j] = v
            return tot, lib, cut
        return hook

    oracle_read, oracle_sum = {}, {}
    for rule in cfgs:
        oracle_read[rule], oracle_sum[rule] = {}, {}
        b_idx = pm_base[rule]
        for variant in ("add", "replace", "ideal"):
            pm_o = J.score_arrangement_on_cube(molecules, base, channels, spec_t1a, tier="dev04", modes=("twins",), hook=make_hook(rule, variant), cube_dir=cdir)
            rep = J.compare_per_molecule(molecules, b_idx.reset_index(drop=True), pm_o, tier="dev04", modes=("twins",))["twins"]
            oracle_read[rule][variant] = {s_: rep[s_] for s_ in ("np_0_4", "enveda_0_4", "timsbench", "public_np_0_4", "enveda_light_le348")}
            v_idx = pm_o.set_index(pm_o.molecule_id.astype(str))
            sums = {}
            for ds, d in dss.items():
                m04 = [m for m, ok in zip(d.mols, d.in04) if ok]
                dr = np.nan_to_num(v_idx.reindex(m04)["rr_twins"].to_numpy(np.float64)) - np.nan_to_num(b_idx.reindex(m04)["rr_twins"].to_numpy(np.float64))
                sums[ds] = {"sum_change": round(float(dr.sum()), 6), "rise": int((dr > 1e-12).sum()), "fall": int((dr < -1e-12).sum())}
            oracle_sum[rule][variant] = sums
            log(f"(c) {rule} {variant}: np_0_4 {rep['np_0_4']['diff']:+.4f} ({rep['np_0_4']['better']}/{rep['np_0_4']['worse']}), "
                f"enveda_0_4 {rep['enveda_0_4']['diff']:+.4f}, timsbench {rep['timsbench']['diff']:+.4f}, sums {sums}")
    out["b_who_could_gain_twins"] = b_out
    out["c_oracle"] = {"construction": c_out, "judge_kernel_paired_change_twins": oracle_read, "sum_of_change_in_reciprocal_rank_folds_0_4": oracle_sum}

    slice_masks = J.build_slice_masks(molecules, tier="dev04")

    def scaled(rule):
        n_np = int(slice_masks["np_0_4"].sum())  # the judge's slice (a molecule without candidates counts, with 0)
        n_env = int(slice_masks["enveda_0_4"].sum())
        P_t = sum(b_out[rule][ds]["population_b_best_other_not_first"]["molecules"] for ds in TIMS_DS)
        P_env = b_out[rule]["enveda_natural_products"]["population_b_best_other_not_first"]["molecules"]
        C_t = sum(c_out[rule][ds]["covered"] for ds in TIMS_DS)
        C_env = c_out[rule]["enveda_natural_products"]["covered"]
        tot_add = sum(oracle_sum[rule]["add"][ds]["sum_change"] for ds in TIMS_DS)
        tot_rep = sum(oracle_sum[rule]["replace"][ds]["sum_change"] for ds in TIMS_DS)
        tot_ideal = sum(oracle_sum[rule]["ideal"][ds]["sum_change"] for ds in TIMS_DS)
        env_add = oracle_sum[rule]["add"]["enveda_natural_products"]["sum_change"]
        mean_c = tot_add / C_t if C_t else None
        return {"np_0_4_molecules": n_np, "enveda_0_4_molecules": n_env,
                "population_b_timstof_queries": P_t, "population_b_enveda": P_env, "covered_timstof_queries": C_t, "covered_enveda": C_env,
                "coverage_share_of_population": round(C_t / P_t, 4) if P_t else None,
                "coverage_share_of_np_0_4": round(C_t / n_np, 4), "coverage_share_of_enveda_0_4": round(C_env / n_env, 4),
                "oracle_add_measured_np_0_4": round(tot_add / n_np, 4), "oracle_replace_measured_np_0_4": round(tot_rep / n_np, 4),
                "oracle_add_measured_enveda_0_4": round(env_add / n_env, 4),
                "oracle_add_mean_change_per_covered_molecule": None if mean_c is None else round(mean_c, 4),
                "oracle_add_scaled_np_0_4": None if (mean_c is None or C_t < MIN_COVERED) else round(mean_c * P_t / n_np, 4),
                "oracle_add_scaled_enveda_0_4": None if not C_env else round(env_add / C_env * P_env / n_env, 4),
                "ideal_ceiling_np_0_4": round(tot_ideal / n_np, 4),
                "ideal_ceiling_enveda_0_4": round(oracle_sum[rule]["ideal"]["enveda_natural_products"]["sum_change"] / n_env, 4)}
    out["c_oracle"]["scaled"] = {rule: scaled(rule) for rule in cfgs}
    log("(c) scaled:", json.dumps(out["c_oracle"]["scaled"]))

    # ---------------- (d) the harm side in noref
    for rule, cfg in cfgs.items():
        d_rule = {}
        # the last delta: the median instrument gap of (a), the uplift a perfect translation gives a true match
        gap = out["a_pairs"]["similarity"].get("instrument_gap_rule_t1a", {}).get("gap_best_timstof_minus_best_other", {}).get("median")
        deltas = list(DELTAS) + ([round(float(gap), 4)] if gap is not None and gap > 0 else [])
        for ds, d in dss.items():
            rows = np.arange(len(d.sub))
            hid = d.hidden["noref"]
            lib_all, eff = rule_lib(cfg, d, ref, rows, hid)
            lT = rule_lib(cfg, d, ref, rows, hid, visible=T)[0]
            lOQ = rule_lib(cfg, d, ref, rows, hid, visible=OQ)[0]
            row04 = d.in04[d.mol_arr]
            prom = np.nan_to_num(lib_all, nan=-1) >= eff
            wrong = prom & ~d.is_ans & row04
            by = np.where(np.nan_to_num(lOQ, nan=-1) >= np.nan_to_num(lT, nan=-1), "Orbitrap/QTOF", "timsTOF")
            by = np.where(np.isfinite(lOQ) | np.isfinite(lT), by, "other classes")
            place = pm_base[rule].reindex(d.mols)["place_noref"].to_numpy(np.float64)
            first = place == 1
            mol_has_prom = np.zeros(len(d.mols), bool)
            mol_has_prom[d.mol_arr[prom & row04]] = True
            near = {}
            for dl in deltas:
                nm = (~prom) & (~d.is_ans) & row04 & np.isfinite(lOQ) & (lOQ >= eff - dl)
                mols_nm = np.zeros(len(d.mols), bool)
                mols_nm[d.mol_arr[nm]] = True
                near[str(dl)] = {"wrong_candidates": int(nm.sum()), "molecules": int(mols_nm.sum()),
                                 "molecules_answer_at_place_1_now": int((mols_nm & first & ~mol_has_prom).sum()),
                                 "molecules_answer_at_place_2_25_now": int((mols_nm & (place >= 2) & (place <= 25)).sum())}
            d_rule[ds] = {"wrong_promotions_folds_0_4": int(wrong.sum()),
                          "molecules_with_a_wrong_promotion": int(len(np.unique(d.mol_arr[wrong]))),
                          "wrong_promotions_by_best_reference_instrument": pd.Series(by[wrong]).value_counts().to_dict(),
                          "molecules_answer_at_place_1": int((first & d.in04).sum()),
                          "near_miss_wrong_candidates_by_delta": near}
        d_out[rule] = {"deltas": deltas, "datasets": d_rule}
    out["d_harm_noref"] = d_out

    # ---------------- (e) the records on the hidden test
    out["e_hidden_test_records"] = [
        {"path": "legacy-pipeline/results/kaggle/README.md",
         "quote": "About one test molecule in six is found by library search at all. [...] the two leaderboard numbers give p1 about 0.19 and p2 about 0 [...] so p2 is anywhere from 0 to about 0.3 and p1 from 0.16 to 0.19."},
        {"path": "legacy-pipeline/results/kaggle/README.md",
         "quote": "class-1 molecules whose references are too sparse or too different in condition to reach 0.7 are counted in p2 here, so p1 is a lower bound on \"has public [reference spectra]\""},
        {"path": "pipeline/results/isomer_rank/library_term.md",
         "quote": "Library search alone scored 0.169 on the public board, which suggests that about a fifth of the hidden test's molecules have reference spectra."},
        {"path": "pipeline/results/isomer_rank/library_recall.md",
         "quote": "the gain on the molecules with a reference left (+0.012) times the 16 to 19 % of the hidden test with a public reference: +0.002."},
        {"path": "pipeline/results/isomer_rank/library_term.md",
         "quote": "the hidden test's molecules with references will have references from other laboratories and instruments, as CASMI's do"},
        {"path": "pipeline/results/isomer_rank/library_recall.md",
         "quote": "The hidden test is timsTOF; most references come from other instruments, so a true match can score under the cut."},
        {"path": "pipeline/results/failure_study/cases.md",
         "quote": "The shares of those three classes in the hidden test. I found no primary source in the repository for the statement that a minority have reference spectra; the records assert it."},
        {"path": "pipeline/results/board_probes/README.md (probes on wave_d_s4)",
         "quote": "The answer is at place 1 for 43.3% of molecules [...] at places 2 to 25 for about 15.3% [...] About 38% (31% to 46%) have no answer in the first 75 places."},
    ]
    out["e_note"] = ("No record measures the instruments of the hidden test's references. The closest public set, Enveda natural products, is "
                     "described in b_who_could_gain_twins (best_visible_reference_class): with twins hidden, its answers' references are mostly Orbitrap and QTOF.")

    # ---------------- decision
    s = out["c_oracle"]["scaled"][PRIMARY]
    reasons = []
    if s["population_b_timstof_queries"] < MIN_POPULATION:
        reasons.append(f"population of (b) on np_0_4 twins (timsTOF queries) {s['population_b_timstof_queries']} < {MIN_POPULATION}")
    if s["oracle_add_scaled_np_0_4"] is not None and s["oracle_add_scaled_np_0_4"] < MIN_SCALED_ORACLE:
        reasons.append(f"oracle add scaled to np_0_4 {s['oracle_add_scaled_np_0_4']:+.4f} < +{MIN_SCALED_ORACLE}")
    if s["oracle_add_scaled_np_0_4"] is None and s["ideal_ceiling_np_0_4"] < MIN_SCALED_ORACLE:
        reasons.append(f"fewer than {MIN_COVERED} covered molecules; ideal ceiling {s['ideal_ceiling_np_0_4']:+.4f} < +{MIN_SCALED_ORACLE}")
    if s["ideal_ceiling_np_0_4"] < MIN_SCALED_ORACLE:
        reasons.append(f"ideal ceiling on np_0_4 {s['ideal_ceiling_np_0_4']:+.4f} < +{MIN_SCALED_ORACLE}")
    out["decision"] = {"verdict": "STOP" if reasons else "PASS", "reasons": reasons, "seconds": round(time.time() - t0, 1)}
    OUT_JSON.write_text(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    log("decision:", out["decision"])


if __name__ == "__main__":
    main()
