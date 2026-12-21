"""Read a PrePool-MultiSpec checkpoint on the dev04 cube (CPU), after the GPU run; and the bit-exact check on real rows.

How the score enters the stack (fixed before any read of the model on the cube; README "Decision rule"). The PrePool
residual `delta` is computed in ranker B's space (the trained gate over B). Two channels, both through the shipped
`zscore_mean` of the four ens4 checkpoints, with no combiner weight and no prior refitted (the judge's frozen preset
`wave_d_s4_t1a`):
  * PRIMARY `prepool_ens4` (the idea's "zero gate over the frozen ens4"): every checkpoint column j becomes
    c_j + delta * sd_j / sd_B, sd being the per-molecule sample standard deviation over the molecule's finite rows,
    so that each column moves by the same number of its own standard deviations and zscore_mean carries the residual
    at full weight;
  * SECONDARY `prepool_b` (reported, not used for the decision): only cos_B_ema becomes cos_B_ema + delta; the other
    three columns are the cube's (the residual at about a quarter of the ranker term's weight).
The cube's own columns are the base, so a molecule with fewer than two used spectra keeps the cube's values bit for
bit in both channels.

`main` (after the GPU run, CPU only, at most 4 threads and 4 processes):
  1. For every development molecule of the cube's four datasets (folds 0 to 4; `external_check` rows keep the cube's
     value), with the cube's own spectra view (up to 3 spectra, dev04_cube._spectra_parquet_for): ranker B's query
     vectors and the candidates' structure vectors, with the shipped functions (Ranker.embed_spectra; fingerprint +
     Ranker.embed_dense).
  2. delta of every candidate row (prepool_multispec.PrePoolResidual), 0 for a molecule with fewer than two used
     spectra.
  3. Three channels in a writable copy of the cube in this worktree's build/: `prepool_ens4` (primary), `prepool_b`
     (secondary) and `prepool_zero` (delta = 0, the control, which must read exactly 0 against the baseline).
  4. judge.py cube, tier dev04, baseline and preset wave_d_s4_t1a, modes noref and nolib, the ranker columns overridden
     to the channel's four columns. The control runs with --no-log; the two variants are logged unless --no-log is
     given (two reads: the ledger counts both).
  5. The decision rule (DECISION below) applied to the judge's record; eval_dev04.json written next to this script.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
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
from pipeline.paths import DEV04_CUBE, INPUTS, OUT  # noqa: E402

EXP = "track3_prepool_multispec"
RESULTS = ROOT / "pipeline" / "results" / EXP
WORK = OUT / EXP / "eval"
B_CKPT = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt"
B_SHA256 = "6aa0d7ef2b46"  # prefix; the full digest is checked against the checkpoint's own record at load
ADDUCT_TABLE = "formate_equal"
ENS4_COLS = ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")
SLICES_READ = ("np_0_4", "np_cho", "np_chno", "enveda_0_4", "timsbench", "np_both_polarities", "dev_pubchem_only")
# The decision rule, fixed before any read (README, "Decision rule"); the Track 3 gate of the roadmap
DECISION = {
    "primary_checkpoint": "prepool_best_ema.pt (best EMA on the internal validation panel; no other checkpoint is read on the cube)",
    "enters_stack": ("PRIMARY prepool_ens4: every ens4 column c_j + delta * sd_j / sd_B (per-molecule sample sd over finite rows), "
                     "then the shipped zscore_mean; SECONDARY prepool_b (reported only): cos_B_ema + delta; combiner and priors frozen"),
    "channel_for_decision": "prepool_ens4",
    "mode_for_gate": "noref",
    "np_cho_min_gain": 0.020, "np_cho_ci_low_above": 0.0,
    "np_chno_min": -0.005,
    "enveda_0_4_fall": "a paired difference (point estimate) below 0.000 in noref mode",
    "timsbench_fall": "a paired difference (point estimate) below 0.000 in noref mode",
    "judge_verdict_required": "KEEP",
    "control_must_read_zero": True,
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def molecule_spectra(smol: np.ndarray, n_mol: int) -> list[np.ndarray]:
    smol = np.asarray(smol, np.int64)
    order = np.argsort(smol, kind="stable")
    per = np.bincount(smol, minlength=n_mol)
    first = np.r_[0, np.cumsum(per)]
    return [order[first[m]:first[m + 1]] for m in range(n_mol)]


def structure_vectors(ranker, smiles: list[str], processes: int, chunk: int = 4096) -> np.ndarray:
    """B's structure vectors of `smiles` with the shipped functions (fingerprint.fingerprints, Ranker.embed_dense: rounded
    through float16); NaN rows where RDKit cannot parse."""
    from pipeline.isomer_rank import fingerprint
    fps = fingerprint.fingerprints(list(smiles), processes=max(1, processes))
    d = ranker.model.spectrum_encoder.d_model
    out = np.full((len(smiles), d), np.nan, np.float32)
    for s in range(0, len(smiles), chunk):
        e = min(s + chunk, len(smiles))
        out[s:e] = ranker.embed_dense(fps.dense(s, e))
    out[~fps.ok] = np.nan
    return out


def prepool_delta(model, ranker, spec: dict, mol: np.ndarray, row_struct: np.ndarray, n_mol: int, *, weights: str = ADDUCT_TABLE,
                  query_vectors: np.ndarray | None = None, batch: int = 8, budget: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """delta of every row (float64; 0.0 for a molecule with fewer than two used spectra, and for a row without a
    structure vector). `row_struct` (rows, d): each row's structure vector. Used spectra and their weights are the
    shipped ones (contrastive.used_spectra, adduct_weights)."""
    import torch
    from pipeline.isomer_rank import contrastive
    from pipeline.isomer_rank import prepool_multispec as P
    budget = int(budget or P.TOKEN_BUDGET)
    q = ranker.embed_spectra(*contrastive.query_inputs(spec)) if query_vectors is None else np.asarray(query_vectors, np.float32)
    has_peaks = np.diff(spec["off"]) > 0
    finite = np.isfinite(q).all(axis=1)
    spec_of = molecule_spectra(spec["mol"], n_mol)
    w_all = contrastive.adduct_weights(spec["adduct"], weights)
    mol = np.asarray(mol, np.int64)
    rows_of = molecule_spectra(mol, n_mol)
    delta = np.zeros(len(mol), np.float64)
    todo: list[tuple[int, dict, np.ndarray]] = []
    stats = {"molecules": int(n_mol), "molecules_k_ge_2": 0, "molecules_over_k_max": 0}
    for m in range(n_mol):
        sp = spec_of[m]
        if not len(sp) or not len(rows_of[m]):
            continue
        used = contrastive.used_spectra(has_peaks[sp], finite[sp])
        su = sp[used]
        if len(su) < 2:
            continue
        stats["molecules_k_ge_2"] += 1
        if len(su) > P.K_MAX:
            stats["molecules_over_k_max"] += 1
            su = su[np.argsort(-w_all[su], kind="stable")[:P.K_MAX]]
            su = np.sort(su)
        items = [{"mz": spec["mz"][spec["off"][j]:spec["off"][j + 1]], "intensity": spec["it"][spec["off"][j]:spec["off"][j + 1]],
                  "precursor_mz": float(spec["precursor"][j]), "adduct": spec["adduct"][j], "energies": spec["energies"][j]} for j in su]
        lay = P.layout(items, weights=w_all[su].tolist(), budget=budget)
        todo.append((m, lay, P.pooled_direction(q[su], w_all[su])))
    model.eval()
    with torch.no_grad():
        for s in range(0, len(todo), batch):
            part = todo[s:s + batch]
            b = P.collate_layouts([lay for _, lay, _ in part])
            n_tok = int((b["slot"] >= 0).sum(dim=1).max())
            for key in ("spec", "slot", "tok_adduct", "tok_pol", "tok_energy"):
                b[key] = b[key][:, :n_tok]  # padding is masked as keys: trimming it does not change the output
            h = model.encoder(b)
            for i, (m, lay, ebar) in enumerate(part):
                r = rows_of[m]
                t = torch.from_numpy(np.nan_to_num(row_struct[r], nan=0.0)).unsqueeze(0)
                d = model.delta(h[i:i + 1], torch.from_numpy(ebar).unsqueeze(0), t, b["k"][i:i + 1]).squeeze(0).double().numpy()
                d[~np.isfinite(row_struct[r]).all(axis=1)] = 0.0
                delta[r] = d
    return delta, stats


def bit_exact_check(n_k1: int = 3, n_k2: int = 3, threads: int = 2, processes: int = 1, max_rows: int = 25,
                    dataset: str = "enveda_natural_products", seed: int = 0) -> dict[str, Any]:
    """Real cube rows: the shipped ranker B's cosine (contrastive.cosines) against the PrePool score (the same cosine
    plus delta) with the gate at zero (every molecule), then with an open gate (one-spectrum molecules)."""
    import torch
    from pipeline.isomer_rank import contrastive, stage
    from pipeline.isomer_rank import prepool_multispec as P
    mols_t = pq.read_table(DEV04_CUBE / "molecules.parquet").to_pandas()
    base = pq.read_table(DEV04_CUBE / "base_candidates.parquet", columns=["dataset", "molecule_id", "orig_row", "smiles"]).to_pandas()
    ids = sorted(mols_t.loc[(mols_t.dataset == dataset) & (mols_t.fold.astype(str) != "external_check"), "molecule_id"].astype(str))
    spath = DC._spectra_parquet_for(dataset)
    spec_all = stage.read_spectra(spath, ids, ranker_columns=True)
    k_of = np.bincount(spec_all["mol"], minlength=len(ids))
    has_rows = set(base.loc[base.dataset == dataset, "molecule_id"].astype(str))
    k1 = [m for i, m in enumerate(ids) if k_of[i] == 1 and m in has_rows][:n_k1]
    k2 = [m for i, m in enumerate(ids) if k_of[i] >= 2 and m in has_rows][:n_k2]
    mols = sorted(k1 + k2)
    spec = stage.read_spectra(spath, mols, ranker_columns=True)
    sub = base[(base.dataset == dataset) & base.molecule_id.astype(str).isin(mols)].sort_values(["molecule_id", "orig_row"])
    sub = sub.groupby("molecule_id", sort=True).head(max_rows)
    pos = {m: i for i, m in enumerate(mols)}
    mol = sub.molecule_id.astype(str).map(pos).to_numpy(np.int64)
    uniq, kc = np.unique(sub.smiles.astype(str).to_numpy(), return_inverse=True)
    ranker = contrastive.Ranker(B_CKPT, threads=threads, device="cpu", log=lambda *a: None)
    shipped = contrastive.cosines(ranker, mol, kc.astype(np.int64), lambda c: [uniq[int(i)] for i in c], spec, len(mols),
                                  weights=ADDUCT_TABLE, processes=processes, log=lambda *a: None)["cosine"]
    sv = structure_vectors(ranker, list(uniq), processes)[kc]
    model = P.build_from_ranker(ranker.model)
    d0, _ = prepool_delta(model, ranker, spec, mol, sv, len(mols))
    score0 = shipped + d0
    torch.manual_seed(seed)
    with torch.no_grad():
        model.gate.weight.normal_(0.0, 0.02)
    d1, st = prepool_delta(model, ranker, spec, mol, sv, len(mols))
    score1 = shipped + d1
    k_mol = np.bincount(spec["mol"], minlength=len(mols))[mol]
    eq = lambda a, b: bool(np.array_equal(a, b, equal_nan=True))  # noqa: E731
    return {"dataset": dataset, "n_k1": len(k1), "n_k2": len(k2), "rows": int(len(mol)),
            "gate_zero_all_equal": eq(score0, shipped) and bool((d0 == 0).all()),
            "open_gate_k1_equal": eq(score1[k_mol == 1], shipped[k_mol == 1]),
            "open_gate_k2_changed": bool(np.nanmax(np.abs(score1[k_mol >= 2] - shipped[k_mol >= 2])) > 0),
            "open_gate_k2_max_abs_delta": float(np.nanmax(np.abs(d1[k_mol >= 2]))), "stats": st}


# ------------------------------------------------------------------------------------------------------ the cube read


def score_cube(ckpt: Path, threads: int, processes: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The cube's ranker_ens4 channel with cos_B_ema + delta, for every development molecule."""
    import torch
    from pipeline.isomer_rank import contrastive, stage
    from pipeline.isomer_rank import prepool_multispec as P
    torch.set_num_threads(threads)
    man = json.loads((DEV04_CUBE / "manifest.json").read_text())
    DC.assert_no_casmi(man["datasets"])
    mols_t = pq.read_table(DEV04_CUBE / "molecules.parquet").to_pandas()
    base = pq.read_table(DEV04_CUBE / "base_candidates.parquet", columns=["dataset", "molecule_id", "key", "orig_row", "smiles"]).to_pandas()
    ens4 = pq.read_table(DEV04_CUBE / "channels" / "ranker_ens4.parquet").to_pandas()
    if not (ens4[list(DC.KEY_COLS)].astype(str).to_numpy() == base[list(DC.KEY_COLS)].astype(str).to_numpy()).all():
        raise RuntimeError("the cube's ranker_ens4 channel is not aligned with base_candidates")
    ranker = contrastive.Ranker(B_CKPT, threads=threads, device="cpu", log=log)
    if not ranker.sha256.startswith(B_SHA256):
        raise RuntimeError(f"{B_CKPT}: SHA-256 {ranker.sha256[:12]}..., not ranker B's {B_SHA256}...")
    model, meta = P.load_checkpoint(ckpt, ranker.model, base_sha256=ranker.sha256)
    delta_all = np.zeros(len(base), np.float64)
    stats: dict[str, Any] = {"checkpoint": str(ckpt), "checkpoint_sha256": P.sha256_file(ckpt), "base_sha256": ranker.sha256, "datasets": {}}
    for ds in man["datasets"]:
        ids = sorted(mols_t.loc[(mols_t.dataset == ds) & (mols_t.fold.astype(str) != "external_check"), "molecule_id"].astype(str))
        sel = ((base.dataset == ds) & base.molecule_id.astype(str).isin(ids)).to_numpy()
        rows = np.flatnonzero(sel)
        if not len(rows):
            continue
        sub = base.iloc[rows]
        with_rows = sorted(set(sub.molecule_id.astype(str)))
        pos = {m: i for i, m in enumerate(with_rows)}
        mol = sub.molecule_id.astype(str).map(pos).to_numpy(np.int64)
        spath = DC._spectra_parquet_for(ds)
        spec = stage.read_spectra(spath, with_rows, ranker_columns=True)
        t0 = time.time()
        uniq, kc = np.unique(sub.smiles.astype(str).to_numpy(), return_inverse=True)
        sv = structure_vectors(ranker, list(uniq), processes)
        d, st = prepool_delta(model, ranker, spec, mol, sv[kc], len(with_rows), budget=int(meta.get("token_budget", P.TOKEN_BUDGET)))
        delta_all[rows] = d
        st.update({"rows": int(len(rows)), "spectra_file": str(spath), "spectra_sha256": P.sha256_file(spath), "seconds": round(time.time() - t0, 1),
                   "delta_abs_mean_k_ge_2": float(np.abs(d[d != 0]).mean()) if (d != 0).any() else 0.0})
        stats["datasets"][ds] = st
        log(f"  {ds}: {len(rows):,} rows, {st['molecules_k_ge_2']:,} molecules with two or more used spectra, {st['seconds']} s")
    g = (base.dataset.astype(str) + "::" + base.molecule_id.astype(str)).to_numpy()
    chans = channels_from_delta(ens4, delta_all, g)
    # the K = 1 identity on the cube itself
    same = delta_all == 0
    stats["rows_unchanged"] = int(same.sum())
    stats["rows_unchanged_bit_exact"] = all(
        bool(np.array_equal(ch[c].to_numpy()[same], ens4[c].to_numpy(np.float64)[same], equal_nan=True)) for ch in chans.values() for c in ENS4_COLS)
    # the score scale (variance locked): per-molecule std of each column before and after
    stats["per_molecule_std"] = {}
    for name, ch in chans.items():
        for c in ENS4_COLS:
            s_old = pd.Series(ens4[c].to_numpy(np.float64)).groupby(g).std()
            s_new = pd.Series(ch[c].to_numpy()).groupby(g).std()
            stats["per_molecule_std"][f"{name}:{c}"] = {"before_mean": float(s_old.mean()), "after_mean": float(s_new.mean()),
                                                        "ratio_median": float((s_new / s_old).replace([np.inf, -np.inf], np.nan).median())}
    return chans, stats


def channels_from_delta(ens4: pd.DataFrame, delta: np.ndarray, group: np.ndarray) -> dict[str, pd.DataFrame]:
    """The three channels from the per-row delta (module doc). `group`: one label per row (dataset::molecule)."""
    delta = np.asarray(delta, np.float64)
    codes = pd.factorize(group)[0]
    def sd(col: np.ndarray) -> np.ndarray:
        fin = np.isfinite(col)
        out = pd.Series(np.where(fin, col, np.nan)).groupby(codes).std(ddof=1)  # NaN rows are skipped
        return out.to_numpy()[codes]
    sd_b = sd(ens4["cos_B_ema"].to_numpy(np.float64))
    chans: dict[str, pd.DataFrame] = {}
    for name in ("prepool_ens4", "prepool_b", "prepool_zero"):
        ch = ens4[list(DC.KEY_COLS)].copy()
        for c in ENS4_COLS:
            col = ens4[c].to_numpy(np.float64)
            if name == "prepool_zero":
                ch[c] = col
            elif name == "prepool_b":
                ch[c] = col + delta if c == "cos_B_ema" else col
            else:
                if c == "cos_B_ema":
                    ch[c] = col + delta
                else:
                    f = np.where(np.isfinite(sd_b) & (sd_b > 1e-12), sd(col) / np.where(sd_b > 1e-12, sd_b, 1.0), 0.0)
                    f = np.where(np.isfinite(f), f, 0.0)
                    ch[c] = np.where(delta != 0, col + delta * f, col)
        chans[name] = ch
    return chans


def copy_cube(dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    for p in DEV04_CUBE.rglob("*"):
        rel = p.relative_to(DEV04_CUBE)
        if p.is_dir():
            (dst / rel).mkdir(parents=True, exist_ok=True)
        else:
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dst / rel)


def run_judge(cube: Path, channel: str, out_json: Path, *, no_log: bool) -> dict[str, Any]:
    rc = [[channel, c] for c in ENS4_COLS]
    cmd = [sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "cube", "--cube", str(cube), "--tier", "dev04",
           "--baseline", "wave_d_s4_t1a", "--preset", "wave_d_s4_t1a", "--modes", "noref,nolib",
           "--override", f"ranker_cols={json.dumps(rc)}", "--override", f"name={EXP}_{channel}", "--out-json", str(out_json)]
    if no_log:
        cmd.append("--no-log")
    log("  judge: " + " ".join(cmd[2:]))
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if r.returncode != 0:
        raise RuntimeError(f"judge failed for {channel}: {r.stderr[-3000:]}")
    return json.loads(out_json.read_text())


def apply_decision(res: dict[str, Any], control: dict[str, Any]) -> dict[str, Any]:
    rep = res["report"][DECISION["mode_for_gate"]]
    cho, chno, env, tims = (rep.get(s, {}) for s in ("np_cho", "np_chno", "enveda_0_4", "timsbench"))
    ctl = control["report"][DECISION["mode_for_gate"]]
    control_zero = all(abs(float(ctl.get(s, {}).get("diff") or 0.0)) == 0.0 for s in SLICES_READ if s in ctl)
    env_fall = env.get("diff") is not None and float(env["diff"]) < 0
    tims_fall = tims.get("diff") is not None and float(tims["diff"]) < 0
    checks = {
        "control_reads_zero": control_zero,
        "judge_keep": res.get("verdict") == DECISION["judge_verdict_required"],
        "np_cho_gain": cho.get("diff") is not None and float(cho["diff"]) >= DECISION["np_cho_min_gain"] and float(cho["ci95"][0]) > DECISION["np_cho_ci_low_above"],
        "np_chno_no_fall": chno.get("diff") is not None and float(chno["diff"]) >= DECISION["np_chno_min"],
        "enveda_no_fall": not env_fall,
        "timsbench_no_fall": not tims_fall,
    }
    return {"checks": checks, "track3_gate": all(checks.values()), "verdict_judge": res.get("verdict")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", type=Path, default=OUT / EXP / "colab_run" / "prepool_best_ema.pt")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--no-log", action="store_true", help="do not log the variant's judge run in the swarm's ledger")
    ap.add_argument("--bit-exact-only", action="store_true")
    a = ap.parse_args(argv)
    if a.threads > 4 or a.processes > 4:
        raise SystemExit("at most 4 threads and 4 processes")
    os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))
    WORK.mkdir(parents=True, exist_ok=True)
    if a.bit_exact_only:
        print(json.dumps(bit_exact_check(threads=a.threads, processes=a.processes), indent=1))
        return 0
    log("bit-exact check on real cube rows")
    be = bit_exact_check(threads=a.threads, processes=a.processes)
    if not (be["gate_zero_all_equal"] and be["open_gate_k1_equal"]):
        raise SystemExit(f"bit-exact check failed: {be}")
    log("scoring the cube")
    chans, stats = score_cube(a.ckpt, a.threads, a.processes)
    if not stats["rows_unchanged_bit_exact"]:
        raise SystemExit("rows with delta 0 do not keep the cube's value bit for bit")
    cube = WORK / "dev04_cube_prepool"
    copy_cube(cube)
    for name, ch in chans.items():
        p_ch = WORK / f"chan_{name}.parquet"
        pq.write_table(pa.Table.from_pandas(ch, preserve_index=False), p_ch)
        DC.register_channel(cube, name, p_ch, source=f"{EXP} {a.ckpt.name} ({name})")
    control = run_judge(cube, "prepool_zero", WORK / "judge_control.json", no_log=True)
    res = run_judge(cube, "prepool_ens4", WORK / "judge_primary.json", no_log=a.no_log)
    sec = run_judge(cube, "prepool_b", WORK / "judge_secondary.json", no_log=a.no_log)
    shutil.copyfile(WORK / "judge_control.json", RESULTS / "judge_cube_dev04_control.json")
    shutil.copyfile(WORK / "judge_primary.json", RESULTS / "judge_cube_dev04.json")
    shutil.copyfile(WORK / "judge_secondary.json", RESULTS / "judge_cube_dev04_secondary_b_only.json")
    dec = apply_decision(res, control)
    rec = {"experiment": EXP, "decision_rule": DECISION, "bit_exact_check": be, "scoring": stats, "decision": dec,
           "slices": {m: {s: res["report"][m].get(s) for s in SLICES_READ} for m in ("noref", "nolib")},
           "secondary_b_only": {"verdict": sec.get("verdict"), "slices": {m: {s: sec["report"][m].get(s) for s in SLICES_READ} for m in ("noref", "nolib")}},
           "casmi_files_read": 0, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (RESULTS / "eval_dev04.json").write_text(json.dumps(rec, indent=1, default=float) + "\n")
    log(f"verdict {res.get('verdict')}; Track 3 gate {'PASS' if dec['track3_gate'] else 'FAIL'}: {dec['checks']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
