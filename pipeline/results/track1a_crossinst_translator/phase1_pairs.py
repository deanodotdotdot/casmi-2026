"""Phase 1, step 1 of the cross-instrument translator: the pair study (no cube read, no CASMI file, CPU only).

  OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=4 nice -n 10 .venv/bin/python -I \
      pipeline/results/track1a_crossinst_translator/phase1_pairs.py

The plan and the selection rule are in this folder's README ("Phase 1: plan and decision rules"), written before this
script ran. In short: the pair groups after the training exclusions are split by molecule key (70 % train, 15 %
validation, 15 % test); the translators are fitted on the train split; each held-out timsTOF spectrum is compared, with
the library rule's similarity (`wave_d_s4_t1a`: entropy, matched-peak shrinkage at 4), with its own group's translated
Orbitrap/QTOF spectra (`s_true`) and with translated Orbitrap/QTOF spectra of isomers (same adduct, precursor within
0.005 Da, another key; at most 40 spectra from at most 10 keys, seeded: `s_imp`).

  net = mean over spectra with an impostor of [s_true >= 0.75 and s_true >= s_imp] - [s_imp >= 0.75 and s_imp > s_true]

The variant with the highest validation `net` (identity excluded) is selected; the test split reports it once, paired
against identity, with a bootstrap interval by key. Writes `phase1_pairs.json` beside this file and the fitted models
to this checkout's `build/crossinst_translator/pair_study/`.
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
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank import crossinst_translator as CT  # noqa: E402
from pipeline.isomer_rank import library_match as LM  # noqa: E402
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_JSON = HERE / "phase1_pairs.json"
MODEL_DIR = OUT / "crossinst_translator" / "pair_study"
SEED = 0
N_T, N_O = 4, 6
IMP_KEYS, IMP_ROWS_PER_KEY, PREC_TOL = 10, 4, 0.005
CUT, MIN_MATCHED = 0.75, 4
TAUS = (0.1, 0.2, 0.3, 0.4, 0.5)
NEURAL_EPOCHS = 4
BOOT = 1000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_table(ref: Reference) -> pd.DataFrame:
    cols = ["molecule_key", "adduct", "instrument_class", "ingest_lib", "observation_key", "collision_energy_ev"]
    at = pq.read_table(INPUTS / "clean" / "combined.parquet", columns=cols)
    e = at["collision_energy_ev"].combine_chunks()
    n = len(e)
    flat = pc.list_flatten(e).to_numpy(zero_copy_only=False).astype(np.float64)
    par = pc.list_parent_indices(e).to_numpy(zero_copy_only=False).astype(np.int64)
    ok = np.isfinite(flat)
    s = np.bincount(par[ok], weights=flat[ok], minlength=n)
    c = np.bincount(par[ok], minlength=n)
    t = at.select([c for c in cols if c != "collision_energy_ev"]).to_pandas()
    t["energy_mean"] = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    t["energy_count"] = c
    t["ref_row"] = ref.spectra_of_observation_keys(t.observation_key.tolist())
    return t


def sample_rows(rows: pd.DataFrame, per: int, seed: int) -> pd.DataFrame:
    r = rows.copy()
    r["_r"] = np.random.default_rng(seed).random(len(r))
    r = r[r.groupby(["molecule_key", "adduct"])._r.rank(method="first") <= per]
    return r.drop(columns="_r")


def ragged(groups_of_o: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    ptr = np.zeros(len(groups_of_o) + 1, np.int64)
    ptr[1:] = np.cumsum([len(x) for x in groups_of_o])
    flat = np.concatenate(groups_of_o).astype(np.int64) if groups_of_o else np.zeros(0, np.int64)
    return ptr, flat


def peak_data(ref: Reference, meta: CT.RowMeta, o_rows: np.ndarray):
    gidx, ptr = CT.fragment_peaks(o_rows, ref.spectrum_peak_starts, ref.peak_mz, ref.peak_intensity, ref.spectrum_precursor_mz)
    x_num, x_cat, rid = CT.peak_features(o_rows, ptr, gidx, ref.peak_mz, ref.peak_intensity, ref.spectrum_precursor_mz, meta)
    pol = meta.pol[o_rows][rid]
    return gidx, ptr, x_num, x_cat, pol


def main() -> None:
    t0 = time.time()
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    table = load_table(ref)
    meta = CT.RowMeta.from_table(ref.n, table.ref_row.to_numpy(), table.instrument_class.to_numpy(object), table.ingest_lib.to_numpy(object),
                                 table.adduct.to_numpy(object), table.energy_mean.to_numpy(), table.energy_count.to_numpy())
    log(f"table {len(table):,} rows; reference {ref.n:,} spectra; Orbitrap/QTOF rows {(meta.cls >= 0).sum():,}")

    excl = CT.training_exclusion_keys(ROOT)
    g = CT.pair_groups(table, excl["banned"], excl["gnps_timstof_stress"])
    ga = CT.allowed_groups(g, excl["banned"])
    ga = ga.assign(split=ga.key.map(CT.key_split))
    out: dict = {"what": "Phase 1 pair study of the cross-instrument translator", "casmi_files_read": 0, "seed": SEED,
                 "groups_after_exclusions": int(len(ga)), "groups_by_split": ga.split.value_counts().to_dict(),
                 "keys_by_split": ga.groupby("split").key.nunique().to_dict(),
                 "leakage": {"banned_keys_in_groups": int(ga.key.isin(excl["banned"]).sum()),
                             "keys_in_two_splits": int((ga.groupby("key").split.nunique() > 1).sum())}}
    assert out["leakage"]["banned_keys_in_groups"] == 0 and out["leakage"]["keys_in_two_splits"] == 0
    log("groups:", out["groups_by_split"])

    is_t = (table.instrument_class == "timsTOF") & table.ingest_lib.isin(CT.TIMSTOF_TRAIN_SOURCES) & (table.ref_row >= 0)
    is_o = table.instrument_class.isin(CT.SOURCE_INSTRUMENTS) & (table.ref_row >= 0)
    gk = ga[["key", "adduct", "split"]].rename(columns={"key": "molecule_key"})
    tr = sample_rows(table[is_t].merge(gk, on=["molecule_key", "adduct"]), N_T, SEED)
    orr = sample_rows(table[is_o].merge(gk, on=["molecule_key", "adduct"]), N_O, SEED + 1)
    t_by_g = {k: v.to_numpy(np.int64) for k, v in tr.groupby(["molecule_key", "adduct"]).ref_row}
    o_by_g = {k: v.to_numpy(np.int64) for k, v in orr.groupby(["molecule_key", "adduct"]).ref_row}
    del table

    # ---------------- training data (train split)
    otr = orr[orr.split == "train"]
    o_rows = otr.ref_row.to_numpy(np.int64)
    t_ptr, t_flat = ragged([t_by_g.get((k, a), np.zeros(0, np.int64)) for k, a in zip(otr.molecule_key, otr.adduct)])
    gidx, ptr, x_num, x_cat, pol = peak_data(ref, meta, o_rows)
    keep_t, lr_t, nm = CT.match_targets(ptr, gidx, t_ptr, t_flat, ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz)
    out["training_data"] = {"orbitrap_qtof_spectra": int(len(o_rows)), "fragment_peaks": int(len(gidx)),
                            "share_matched_in_any_timstof": round(float((nm > 0).mean()), 4), "mean_survival": round(float(keep_t.mean()), 4),
                            "median_log_ratio_matched": round(float(np.median(lr_t[nm > 0])), 4)}
    log("training data:", out["training_data"])

    t1 = time.time()
    binned = CT.BinnedTranslator().fit(x_num, x_cat, pol, keep_t, lr_t, nm)
    model, rec = CT.train_peaknet(x_num, x_cat, keep_t, lr_t, nm, seed=SEED, epochs=NEURAL_EPOCHS, threads=4, log=log)
    out["fit_seconds"] = round(time.time() - t1, 1)
    out["peaknet_record"] = rec
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    import torch

    torch.save(model.state_dict(), MODEL_DIR / "peaknet.pt")
    (MODEL_DIR / "peaknet.record.json").write_text(json.dumps(rec, indent=1))
    (MODEL_DIR / "binned.json").write_text(json.dumps(binned.state()))
    log(f"fitted in {out['fit_seconds']} s; peaknet health {rec['health']}")

    # ---------------- evaluation pairs (validation and test)
    ev = tr[tr.split.isin(["val", "test"])][["molecule_key", "adduct", "ref_row", "ingest_lib", "split"]].reset_index(drop=True)
    pool = np.flatnonzero(meta.cls >= 0)
    p_add = np.asarray(ref.spectrum_adduct, np.int64)[pool]
    p_prec = np.asarray(ref.spectrum_precursor_mz, np.float64)[pool]
    p_key = np.asarray(ref.spectrum_key, np.int64)[pool]
    order = np.lexsort((p_prec, p_add))
    pool, p_add, p_prec, p_key = pool[order], p_add[order], p_prec[order], p_key[order]
    code = p_add.astype(np.float64) * 1e5 + p_prec
    rng = np.random.default_rng(SEED + 2)
    tq, tr_o, iq, ir = [], [], [], []
    n_imp = np.zeros(len(ev), np.int64)
    for i, (k, a, t_row) in enumerate(zip(ev.molecule_key, ev.adduct, ev.ref_row)):
        for o in o_by_g.get((k, a), ()):
            tq.append(i)
            tr_o.append(o)
        ta, tp, tk = int(ref.spectrum_adduct[t_row]), float(ref.spectrum_precursor_mz[t_row]), int(ref.spectrum_key[t_row])
        if not np.isfinite(tp):
            continue
        lo = np.searchsorted(code, ta * 1e5 + tp - PREC_TOL, side="left")
        hi = np.searchsorted(code, ta * 1e5 + tp + PREC_TOL, side="right")
        if hi <= lo:
            continue
        cand = np.arange(lo, hi)
        cand = cand[p_key[cand] != tk]
        if len(cand) == 0:
            continue
        keys = np.unique(p_key[cand])
        keys = rng.permutation(keys)[:IMP_KEYS]
        for kk in keys:
            rr = cand[p_key[cand] == kk]
            rr = rng.permutation(rr)[:IMP_ROWS_PER_KEY]
            for r in rr:
                iq.append(i)
                ir.append(int(pool[r]))
                n_imp[i] += 1
    tq, tr_o, iq, ir = (np.asarray(x, np.int64) for x in (tq, tr_o, iq, ir))
    ev["n_impostors"] = n_imp
    out["evaluation"] = {"timstof_spectra": ev.split.value_counts().to_dict(), "true_pairs": int(len(tq)), "impostor_pairs": int(len(iq)),
                         "spectra_with_an_impostor": ev[ev.n_impostors > 0].split.value_counts().to_dict()}
    log("evaluation:", out["evaluation"])

    need = np.unique(np.concatenate([tr_o, ir]))
    gidx_e, ptr_e, xn_e, xc_e, pol_e = peak_data(ref, meta, need)
    sv_b, lm_b = binned.predict(xn_e, xc_e, pol_e)
    sv_n, lm_n = CT.peaknet_predict(model, xn_e, xc_e)
    base_it = np.asarray(ref.peak_intensity)
    orig = base_it[gidx_e].astype(np.float64)
    variants: dict[str, tuple] = {"identity": (None, None, 0.0), "reweight": (None, lm_b, 0.0)}
    for t in TAUS:
        variants[f"keep_shared_{t}"] = (sv_b, None, t)
        variants[f"reweight_keep_{t}"] = (sv_b, lm_b, t)
    variants["neural_0.0"] = (sv_n, lm_n, 0.0)
    for t in TAUS:
        variants[f"neural_{t}"] = (sv_n, lm_n, t)

    wc = np.array(base_it, copy=True)
    q_tq, q_iq = ev.ref_row.to_numpy(np.int64)[tq], ev.ref_row.to_numpy(np.int64)[iq]

    def sims(q, r, it_r):
        return LM._pair_metric(q, r, ref.peak_mz, base_it, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
                               ref.peak_mz, it_r, ref.spectrum_peak_starts, ref.spectrum_precursor_mz, "entropy", BELOW_PRECURSOR, False, MIN_MATCHED)

    per_t: dict[str, pd.DataFrame] = {}
    dropped: dict[str, float] = {}
    for name, (sv, lm, t) in variants.items():
        new = CT.apply_translation(orig, sv, lm, t)
        wc[gidx_e] = new.astype(wc.dtype)
        dropped[name] = round(float(((new <= 0) & (orig > 0)).mean()), 4)
        st = np.full(len(ev), -np.inf)
        si = np.full(len(ev), -np.inf)
        np.maximum.at(st, tq, sims(q_tq, tr_o, wc))
        if len(iq):
            np.maximum.at(si, iq, sims(q_iq, ir, wc))
        per_t[name] = pd.DataFrame({"s_true": st, "s_imp": si})
    wc[gidx_e] = orig.astype(wc.dtype)
    del wc

    def score(df: pd.DataFrame, m: np.ndarray) -> np.ndarray:
        st, si = df.s_true.to_numpy()[m], df.s_imp.to_numpy()[m]
        return ((st >= CUT) & (st >= si)).astype(np.float64) - ((si >= CUT) & (si > st)).astype(np.float64)

    def summary(name: str, m_all: np.ndarray) -> dict:
        df = per_t[name]
        m_imp = m_all & (ev.n_impostors.to_numpy() > 0) & np.isfinite(df.s_true.to_numpy())
        st = df.s_true.to_numpy()
        si = df.s_imp.to_numpy()
        fin = m_all & np.isfinite(st)
        return {"net": round(float(score(df, m_imp).mean()), 4) if m_imp.any() else None,
                "spectra_with_impostor": int(m_imp.sum()),
                "true_share_ge_cut": round(float((st[fin] >= CUT).mean()), 4) if fin.any() else None,
                "true_median": round(float(np.median(st[fin])), 4) if fin.any() else None,
                "impostor_share_ge_cut": round(float((si[m_imp] >= CUT).mean()), 4) if m_imp.any() else None,
                "impostor_median": round(float(np.median(si[m_imp])), 4) if m_imp.any() else None,
                "true_first_and_promoted": round(float(((st[m_imp] >= CUT) & (st[m_imp] >= si[m_imp])).mean()), 4) if m_imp.any() else None,
                "impostor_first_and_promoted": round(float(((si[m_imp] >= CUT) & (si[m_imp] > st[m_imp])).mean()), 4) if m_imp.any() else None,
                "fragment_peaks_dropped_share": dropped[name]}

    split = ev.split.to_numpy()
    res = {s: {name: summary(name, split == s) for name in variants} for s in ("val", "test")}
    out["by_split"] = res
    cands = [v for v in variants if v != "identity"]
    best = max(cands, key=lambda v: (res["val"][v]["net"] if res["val"][v]["net"] is not None else -9, v))
    out["selected"] = {"variant": best, "val_net": res["val"][best]["net"], "val_net_identity": res["val"]["identity"]["net"],
                       "val_gain_over_identity": round(res["val"][best]["net"] - res["val"]["identity"]["net"], 4)}
    log("selected on validation:", out["selected"])

    # test: paired against identity, bootstrap by key
    m_test = (split == "test") & (ev.n_impostors.to_numpy() > 0) & np.isfinite(per_t["identity"].s_true.to_numpy())
    d = score(per_t[best], m_test) - score(per_t["identity"], m_test)
    keys_t = ev.molecule_key.to_numpy()[m_test]
    uk, inv = np.unique(keys_t, return_inverse=True)
    ks = np.bincount(inv, weights=d, minlength=len(uk))
    kn = np.bincount(inv, minlength=len(uk)).astype(np.float64)
    brng = np.random.default_rng(SEED + 3)
    boots = []
    for _ in range(BOOT):
        pick = brng.integers(0, len(uk), len(uk))
        boots.append(ks[pick].sum() / max(kn[pick].sum(), 1))
    out["test_paired_vs_identity"] = {"variant": best, "spectra": int(m_test.sum()), "keys": int(len(uk)), "net_diff": round(float(d.mean()), 4),
                                      "ci95": [round(float(np.quantile(boots, 0.025)), 4), round(float(np.quantile(boots, 0.975)), 4)],
                                      "better": int((d > 0).sum()), "worse": int((d < 0).sum())}
    # test, by timsTOF source
    out["test_by_timstof_source"] = {src: {name: summary(name, (split == "test") & (ev.ingest_lib.to_numpy() == src)) for name in ("identity", best)}
                                     for src in CT.TIMSTOF_TRAIN_SOURCES}
    out["seconds"] = round(time.time() - t0, 1)
    log("test paired vs identity:", out["test_paired_vs_identity"])
    OUT_JSON.write_text(json.dumps(out, indent=1, default=str))
    log("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
