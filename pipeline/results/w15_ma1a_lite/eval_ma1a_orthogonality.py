"""Wave 15 MA-1A-Lite evaluation on development folds 0-4 ONLY (0 CU; run only after the trained checkpoint exists).

Readings, all against the shipped W13-C1 v2 + T07 scores (`w13c1_v2_dev04_scores_t07.parquet`), molecule by molecule:
  (a) model health of the checkpoint record (`pipeline/model_health.py`; a failure stops the evaluation).
  (b) standalone MRR@25 (z-blend `0.75 z(h2) + 0.25 z(h1)`) with a 10,000-draw paired bootstrap on Enveda natural
      products (all and by spectrum regime: dual_pol, multi_add, multi_ce, single), TIMS Bench plant standards,
      Public natural products and GNPS timsTOF stress (folds 0-4).
  (c) orthogonality: mean within-molecule Spearman r of the MA-1A score against GLACIER v2, FLARE v2, FLARE v1 and the
      ranker ens4, and the same for v2 + T07. (No reading on "Answers at places 2 to 25": AGENTS.md forbids it.)
  (d) stacked readings: (d1) a local nested 5-fold OOF softmax linear spectral refit (`stdR == 1.0`, `w >= 0`, NOT
      `combiner_v2`, whose channel allowlist has no slot for a new channel) over 5 channels (ranker, glacier,
      flare_v1, flare_v2 + MA-1A) against the same refit of the 4 shipped channels; priors and formula frozen,
      held-out list (`identity.load_protected`) excluded from fitting; (d2) `judge.py cube --tier dev04` with the
      shipped W13-C1 blend (`w13c1_blend_hook.py`) for MA-1A and for v2 + T07; (d3) `boardsim_ac --split dev_2_3`
      with the same blend (never sealed_1_3). Differences are written unrounded beside the rounded judge numbers.

Read lock: EVERY read runs inside `read_guard.ReadGuard`. The first step builds a development-only copy of the dev04
cube (`build_dev_cube`): every parquet of the cube is read with the row predicate pushed into the reader (`fold in
{"0".."4"}` AND `is_dev04` for molecules, then `molecule_id in <those ids>` for candidates, channels and baselines),
so no other row is ever materialised. The score parquets and the query spectra are read with the same `molecule_id`
predicate. The judge and `boardsim_ac` run IN-PROCESS in the guard's delegated phase on that copy (`--cube`,
`BoardSimContext(cube_dir=...)`): there every parquet under `INPUTS` is protected and a read without a predicate gets
the development `molecule_id` predicate injected; direct Arrow readers are refused on protected paths.
`DC.assert_no_casmi` runs on every dataset list and no path containing `casmi` or `sealed_1_3` is opened.
Model-health gate: the evaluated checkpoint's record AND its raw/EMA sibling must pass `model_health`, and the run must
say `completed` (2,400 of 2,400 steps).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS, OUT  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent
WORK = OUT / "w15_ma1a_lite" / "eval"
DEV_FOLDS = frozenset({"0", "1", "2", "3", "4"})
FORBIDDEN_PATH_PARTS = ("casmi", "sealed_1_3")
V2_T07_SCORES_PQ = INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"
DEFAULT_CKPT = OUT / "w15_ma1a_lite" / "w15-ma1a-lite" / "last_ema.pt"
H1_FRAC = 0.25
N_BOOT = 10_000
CUT = 25
REF_CHANNELS = {"glacier_v2": ("glacier_v2", "g2_hybrid"), "flare_v2": ("flare_v1_v2", "flare_v2_score_fe"),
                "flare_v1": ("flare_v1_v2", "flare_v1_score_legacy"), "ens4": ("ranker_ens4", "cos_ens4_zscore_mean")}
DATASET_SLICES = {"enveda_0_4": "enveda_natural_products", "timsbench": "timsbench_plant_standards",
                  "public_np_0_4": "public_natural_products", "gnps_0_4": "gnps_timstof_stress"}
REFIT_CHANNELS_4 = ("ranker", "glacier", "flare_v1", "flare_v2")
REFIT_NP_SHARE = 0.65
KEY = ["dataset", "molecule_id", "key", "orig_row"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def assert_safe_path(path: Path | str) -> Path:
    p = Path(path)
    low = str(p).lower()
    if any(part in low for part in FORBIDDEN_PATH_PARTS):
        raise PermissionError(f"evaluation lock: refusing to open {p}")
    return p


def dev_only(molecules: pd.DataFrame) -> pd.DataFrame:
    """Keep development molecules only: fold in 0..4 AND is_dev04; never an external_check row."""
    DC.assert_no_casmi(molecules["dataset"].astype(str).unique().tolist())
    keep = molecules["fold"].astype(str).isin(DEV_FOLDS)
    if "is_dev04" in molecules.columns:
        keep &= molecules["is_dev04"].fillna(False).astype(bool)
    out = molecules[keep].reset_index(drop=True)
    if not out["fold"].astype(str).isin(DEV_FOLDS).all():
        raise RuntimeError("evaluation lock: a non-development fold survived the filter")
    return out


def _pred_values(path: Path, column: str, values: list[str]) -> list[Any]:
    t = pq.read_schema(path).field(column).type
    import pyarrow as pa

    return [int(v) for v in values] if pa.types.is_integer(t) else [str(v) for v in values]


def read_dev_rows(path: Path, dev_ids: list[str], columns: list[str] | None = None) -> pd.DataFrame:
    """Read only the rows of development molecules: the predicate is pushed into the parquet reader."""
    p = assert_safe_path(path)
    tbl = pq.read_table(p, columns=columns, filters=[("molecule_id", "in", _pred_values(p, "molecule_id", dev_ids))])
    df = tbl.to_pandas()
    if "dataset" in df.columns:
        DC.assert_no_casmi(df["dataset"].astype(str).unique().tolist())
    return df


def read_dev_molecules(cube: Path) -> pd.DataFrame:
    p = assert_safe_path(cube / "molecules.parquet")
    df = pq.read_table(p, filters=[("fold", "in", sorted(DEV_FOLDS)), ("is_dev04", "==", True)]).to_pandas()
    return dev_only(df)


def build_dev_cube(src: Path = DEV04_CUBE, dst: Path = WORK / "dev04_cube_dev") -> tuple[Path, pd.DataFrame]:
    """Write a development-only copy of the cube; only development rows are ever read from `src`."""
    import pyarrow as pa
    import shutil

    man = json.loads(assert_safe_path(src / "manifest.json").read_text(encoding="utf-8"))
    DC.assert_no_casmi(man.get("datasets", ()))
    mols = read_dev_molecules(src)
    ids = mols["molecule_id"].astype(str).tolist()
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "channels").mkdir(parents=True)
    (dst / "baselines").mkdir()
    (dst / "combiners").mkdir()

    def _write(df: pd.DataFrame, rel: str) -> str:
        out = dst / rel
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out, compression="zstd")
        return sha256_file(out)

    base = read_dev_rows(src / "base_candidates.parquet", ids)
    man["files"] = {"molecules.parquet": {"rows": len(mols), "sha256": _write(mols, "molecules.parquet")},
                    "base_candidates.parquet": {"rows": len(base), "sha256": _write(base, "base_candidates.parquet")}}
    keys = base[KEY].astype(str).to_numpy()
    for name, info in man["channels"].items():
        ch = read_dev_rows(src / info["path"], ids)
        if not (ch[KEY].astype(str).to_numpy() == keys).all():
            raise RuntimeError(f"channel {name} lost row alignment under the development filter")
        info["sha256"] = _write(ch, info["path"])
    for name, info in man.get("baselines", {}).items():
        bmeta = json.loads(assert_safe_path(src / info["json"]).read_text(encoding="utf-8"))
        info["per_mol_sha256"] = _write(read_dev_rows(src / bmeta["per_mol_parquet"], ids), bmeta["per_mol_parquet"])
        shutil.copyfile(src / info["json"], dst / info["json"])
    for info in man.get("combiners", {}).values():
        shutil.copyfile(assert_safe_path(src / info["path"]), dst / info["path"])
    man.update({"n_rows": len(base), "n_molecules_total": len(mols), "dev_only_copy_of": str(src),
                "dev_only_filter": "fold in 0..4 AND is_dev04, pushed into every parquet read"})
    (dst / "manifest.json").write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dst, mols


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def regime_masks(molecules: pd.DataFrame) -> dict[str, np.ndarray]:
    """Mutually exclusive spectrum regimes: dual polarity > several adducts > several spectra (energies) > one spectrum."""
    dual = molecules["has_pos"].fillna(False).astype(bool).to_numpy() & molecules["has_neg"].fillna(False).astype(bool).to_numpy()
    n_add = molecules["adducts_csv"].fillna("").astype(str).map(lambda s: len({a for a in s.split(",") if a.strip()})).to_numpy()
    n_spec = molecules["n_spectra"].fillna(0).astype(int).to_numpy()
    multi_add = ~dual & (n_add > 1)
    single = ~dual & ~multi_add & (n_spec <= 1)
    multi_ce = ~dual & ~multi_add & ~single
    return {"dual_pol": dual, "multi_add": multi_add, "multi_ce": multi_ce, "single": single}


def slice_masks(molecules: pd.DataFrame) -> dict[str, np.ndarray]:
    ds = molecules["dataset"].astype(str).to_numpy()
    out = {name: ds == d for name, d in DATASET_SLICES.items()}
    env = out["enveda_0_4"]
    for r, m in regime_masks(molecules).items():
        out[f"enveda_0_4_{r}"] = env & m
    return out


def _z(v: np.ndarray) -> np.ndarray:
    o = np.zeros_like(v, dtype=np.float64)
    fin = np.isfinite(v)
    if fin.sum() >= 2:
        sd = float(np.std(v[fin]))
        if sd > 1e-12:
            o[fin] = (v[fin] - float(np.mean(v[fin]))) / sd
    return o


def blended(h2: np.ndarray, h1: np.ndarray) -> np.ndarray:
    return (1.0 - H1_FRAC) * _z(h2) + H1_FRAC * _z(h1)


def shortlist_frame(cube: Path, molecules: pd.DataFrame) -> pd.DataFrame:
    """Shortlisted candidates of the development molecules (from the dev-only copy), with their copy row index."""
    cands = read_dev_rows(cube / "base_candidates.parquet", molecules["molecule_id"].astype(str).tolist(),
                          columns=[*KEY, "in_shortlist", "is_answer"])
    cands["row"] = np.arange(len(cands))
    return cands[cands["in_shortlist"].astype(bool).to_numpy()].reset_index(drop=True)


def attach_scores(short: pd.DataFrame, scores: pd.DataFrame, tag: str) -> pd.DataFrame:
    DC.assert_no_casmi(scores["dataset"].astype(str).unique().tolist())
    s = scores[[*KEY, "h2", "h1_bce"]].rename(columns={"h2": f"h2_{tag}", "h1_bce": f"h1_{tag}"})
    for c in ("dataset", "molecule_id", "key"):
        s[c] = s[c].astype(str)
    out = short.copy()
    for c in ("dataset", "molecule_id", "key"):
        out[c] = out[c].astype(str)
    return out.merge(s, on=KEY, how="left", validate="one_to_one")


def per_molecule_rr(short: pd.DataFrame, molecules: pd.DataFrame, col: str) -> tuple[np.ndarray, np.ndarray]:
    rr, place = {}, {}
    for (d, m), g in short.groupby(["dataset", "molecule_id"], sort=False):
        ans = g["is_answer"].to_numpy(bool)
        sc = g[col].to_numpy(np.float64)
        order = np.argsort(-sc, kind="mergesort")
        hits = np.flatnonzero(ans[order])
        p = int(hits[0]) + 1 if hits.size else np.inf
        place[(d, m)] = p
        rr[(d, m)] = 1.0 / p if p <= CUT else 0.0
    keys = list(zip(molecules["dataset"].astype(str), molecules["molecule_id"].astype(str)))
    return (np.array([rr.get(k, 0.0) for k in keys]), np.array([place.get(k, np.inf) for k in keys], dtype=np.float64))


def paired(a_rr, b_rr, a_pl, b_pl, mask, *, n_boot: int = N_BOOT) -> dict[str, Any]:
    from pipeline.evaluation import judge as J

    rep = J.paired_boot(a_rr[mask], b_rr[mask], a_pl[mask], b_pl[mask], n_boot=n_boot)
    if rep.get("n"):
        rep["diff_unrounded"] = float(np.mean(b_rr[mask] - a_rr[mask]))
    return rep


def standalone_reading(short: pd.DataFrame, molecules: pd.DataFrame, *, n_boot: int = N_BOOT) -> dict[str, Any]:
    short = short.copy()
    for tag in ("v2", "ma1a"):
        short[f"z_{tag}"] = np.nan
        for _, idx in short.groupby(["dataset", "molecule_id"], sort=False).indices.items():
            short.loc[short.index[idx], f"z_{tag}"] = blended(short[f"h2_{tag}"].to_numpy()[idx], short[f"h1_{tag}"].to_numpy()[idx])
    a_rr, a_pl = per_molecule_rr(short, molecules, "z_v2")
    b_rr, b_pl = per_molecule_rr(short, molecules, "z_ma1a")
    return {name: paired(a_rr, b_rr, a_pl, b_pl, m, n_boot=n_boot) for name, m in slice_masks(molecules).items()}, short


def orthogonality_reading(cube: Path, short: pd.DataFrame, molecules: pd.DataFrame) -> dict[str, Any]:
    from scipy.stats import spearmanr

    ids = molecules["molecule_id"].astype(str).tolist()
    base = read_dev_rows(cube / "base_candidates.parquet", ids, columns=KEY)
    cols = {}
    for name, (chan, col) in REF_CHANNELS.items():
        t = read_dev_rows(cube / "channels" / f"{chan}.parquet", ids, columns=[*KEY, col])
        if not (t[KEY].astype(str).to_numpy() == base[KEY].astype(str).to_numpy()).all():
            raise RuntimeError(f"channel {chan} is not aligned with base_candidates")
        cols[name] = t[col].to_numpy(np.float64)[short["row"].to_numpy()]
    out: dict[str, Any] = {}
    groups = list(short.groupby(["dataset", "molecule_id"], sort=False).indices.values())
    for tag in ("ma1a", "v2"):
        x_all = short[f"z_{tag}"].to_numpy()
        out[tag] = {}
        for name, y_all in cols.items():
            rs = []
            for idx in groups:
                x, y = x_all[idx], y_all[idx]
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() >= 3 and np.std(x[ok]) > 0 and np.std(y[ok]) > 0:
                    rs.append(float(spearmanr(x[ok], y[ok]).statistic))
            out[tag][name] = {"mean_within_molecule_spearman": float(np.mean(rs)) if rs else None, "n_molecules": len(rs)}
    return out


# ------------------------------------------------------------------------------------------- (d1) out-of-fold refit
def refit_shortlist_inputs(molecules: pd.DataFrame, short: pd.DataFrame, cube: Path) -> dict[str, Any]:
    """The frozen wave_d_s4_t1a stack's per-shortlist parts (prior + formula + f/l/an offset, the four spectral
    channels, the frozen spectral term) and the MA-1A channel aligned to the same rows."""
    from pipeline.evaluation import judge as J
    from pipeline.results.track3_timstof_ssl import eval_timstof_ssl_cube as T3

    if not json.loads((cube / "manifest.json").read_text(encoding="utf-8")).get("dev_only_copy_of"):
        raise RuntimeError("the refit reads only the development-only cube copy (build_dev_cube)")
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube)
    _, cube_mols, base, channels = DC.load_cube(cube, channels=sorted(J.needed_channels_for_spec(spec)))
    cube_mols = dev_only(cube_mols)
    inp = T3.refit_inputs(cube_mols, base, channels, spec, cube)
    rows = []
    ds_col = base["dataset"].astype(str).to_numpy()
    for ds in DC.DEV_DATASETS:  # the same row order as T3.refit_inputs
        idx = np.flatnonzero(ds_col == ds)
        if len(idx):
            rows.append(idx[np.flatnonzero(base["in_shortlist"].to_numpy(bool)[idx])])
    rows = np.concatenate(rows)
    if len(rows) != len(inp["mol"]):
        raise RuntimeError("shortlist row order differs from refit_inputs")
    ma = pd.Series(short["z_ma1a"].to_numpy(), index=short["row"].to_numpy())
    inp["ma1a"] = ma.reindex(rows).to_numpy(np.float64)
    inp["cube_molecules"] = cube_mols
    inp["cube_base"] = base[["molecule_id", "key", "is_answer"]]
    return inp


def _mol_std(x: np.ndarray, mol: np.ndarray, n_mol: int, mask: np.ndarray) -> float:
    from pipeline.isomer_rank import spectral_combiner_v2 as scv2

    return float(scv2.mean_within_mol_std(x, mol, n_mol, valid_mol_mask=mask))


def fit_linear_listwise(inp: dict[str, Any], channels: tuple[str, ...], train_mol: np.ndarray, weight: np.ndarray) -> dict[str, Any]:
    """Non-negative (softmax) weights over within-molecule-std-scaled channels; the spectral term is renormalised so its
    mean within-molecule std equals the frozen stack's on the training molecules (stdR == 1.0, 0% shrinkage)."""
    from scipy.optimize import minimize
    from pipeline.isomer_rank import spectral_combiner_v2 as scv2

    mol, n_mol = inp["mol"], inp["n_mol"]
    X = []
    scales = {}
    for c in channels:
        v, _ = scv2.fill_channel_within_mol_min(np.asarray(inp[c], np.float64), mol, n_mol)
        v = np.nan_to_num(v, nan=0.0)
        scales[c] = max(_mol_std(v, mol, n_mol, train_mol), 1e-9)
        X.append(v / scales[c])
    X = np.stack(X, 1)
    target = _mol_std(inp["spectral"], mol, n_mol, train_mol)
    offset, ans = inp["offset"], inp["answer"]
    row_train = train_mol[mol]
    sel = np.flatnonzero(row_train)
    order = np.argsort(mol[sel], kind="mergesort")
    sel = sel[order]
    starts = np.flatnonzero(np.r_[True, np.diff(mol[sel]) != 0])
    ends = np.r_[starts[1:], len(sel)]

    def spectral(theta):
        w = np.exp(theta - theta.max())
        w = w / w.sum()
        raw = X @ w
        s = target / max(_mol_std(raw, mol, n_mol, train_mol), 1e-12)
        return w, s, s * raw

    def loss(theta):
        _, _, sp = spectral(theta)
        tot = offset + sp
        L = 0.0
        for a, b in zip(starts, ends):
            r = sel[a:b]
            if not ans[r].any():
                continue
            t = tot[r]
            lse = t.max() + np.log(np.exp(t - t.max()).sum())
            L += weight[mol[r[0]]] * (lse - t[ans[r]].max())
        return L

    res = minimize(loss, np.zeros(len(channels)), method="Nelder-Mead", options={"maxiter": 400, "xatol": 1e-4, "fatol": 1e-9})
    w, s, sp = spectral(res.x)
    return {"channels": list(channels), "weights": {c: float(x) for c, x in zip(channels, w)}, "renorm": float(s),
            "scales": scales, "spectral": sp, "std_ratio_train": _mol_std(sp, mol, n_mol, train_mol) / target,
            "loss": float(res.fun)}


def oof_refit_reading(inp: dict[str, Any], molecules: pd.DataFrame, *, n_boot: int = N_BOOT) -> dict[str, Any]:
    from pipeline.evaluation.identity import load_protected
    from pipeline.results.track3_timstof_ssl import eval_timstof_ssl_cube as T3

    cube_mols = inp["cube_molecules"]
    base = inp["cube_base"]
    held14 = {str(k)[:14] for k in load_protected(ROOT / "legacy-pipeline" / "benchmark" / "frozen")["keys"]}
    masks = T3.refit_masks(cube_mols, base, held14)
    mol = inp["mol"]
    arms = {"four": REFIT_CHANNELS_4, "five": (*REFIT_CHANNELS_4, "ma1a")}
    oof = {a: np.full(len(mol), np.nan) for a in arms}
    fits: dict[str, Any] = {a: {} for a in arms}
    for f in sorted(DEV_FOLDS):
        train = masks["dev"] & (masks["fold"] != f) & masks["train_ok"]
        take = masks["fold"][mol] == f
        for a, chans in arms.items():
            fit = fit_linear_listwise(inp, chans, train, masks["weight"])
            if min(fit["weights"].values()) < 0 or abs(fit["std_ratio_train"] - 1.0) > 1e-9:
                raise RuntimeError(f"refit broke a bound: {fit['weights']} stdR {fit['std_ratio_train']}")
            oof[a][take] = (inp["offset"] + fit["spectral"])[take]
            fits[a][f] = {k: fit[k] for k in ("weights", "renorm", "std_ratio_train", "loss")}
    cube_ids = cube_mols["molecule_id"].astype(str).to_numpy()
    sl = pd.DataFrame({"dataset": cube_mols["dataset"].astype(str).to_numpy()[mol], "molecule_id": cube_ids[mol],
                       "is_answer": inp["answer"], **{f"tot_{a}": oof[a] for a in arms}})
    a_rr, a_pl = per_molecule_rr(sl, molecules, "tot_four")
    b_rr, b_pl = per_molecule_rr(sl, molecules, "tot_five")
    return {"rule": "nested 5-fold out of fold on folds 0-4; softmax weights (each >= 0); stdR == 1.0; priors, formula, "
                    "fragment/loss/analogue frozen; NP-balanced molecule weights 0.65/0.35; held-out list excluded from fitting",
            "ranking": "rank of the answer within the shortlist (library rule and judge modes not applied here; see d2)",
            "fits": fits, "five_vs_four": {n: paired(a_rr, b_rr, a_pl, b_pl, m, n_boot=n_boot) for n, m in slice_masks(molecules).items()}}


# ------------------------------------------------------------------------------------------- (d2) judge, (d3) boardsim
def judge_reading(cube: Path, scores_pq: Path, tag: str, out_dir: Path, guard: Any) -> dict[str, Any]:
    """Full-stack judge reading against the frozen wave_d_s4_t1a baseline, on the development-only cube copy. The judge
    runs IN-PROCESS inside the read guard's delegated phase, with the shipped W13-C1 blend hook."""
    from pipeline.evaluation import judge as J

    out_json = out_dir / f"judge_dev04_{tag}.json"
    argv = ["cube", "--cube", str(cube), "--tier", "dev04", "--baseline", "wave_d_s4_t1a", "--preset", "wave_d_s4_t1a",
            "--modes", "noref,twins,nolib", "--hook", "pipeline.results.w15_ma1a_lite.w13c1_blend_hook:apply_cube_hook",
            "--override", f"name=w15_ma1a_{tag}", "--out-json", str(out_json), "--no-log"]
    old = os.environ.get("MA1A_SCORES_PARQUET")
    os.environ["MA1A_SCORES_PARQUET"] = str(assert_safe_path(scores_pq))
    try:
        with guard.delegated_phase():
            rc = J.main(argv)
    finally:
        if old is None:
            os.environ.pop("MA1A_SCORES_PARQUET", None)
        else:
            os.environ["MA1A_SCORES_PARQUET"] = old
    if rc not in (0, None):
        raise RuntimeError(f"judge failed ({tag}): exit {rc}")
    return json.loads(out_json.read_text())


def boardsim_reading(scores: dict[str, pd.DataFrame], cube: Path, guard: Any) -> dict[str, Any]:
    """`boardsim_ac --split dev_2_3` with the shipped blend, inside the read guard's delegated phase, on the
    development-only cube copy."""
    from pipeline.results.w15_ma1a_lite import w13c1_blend_hook as H

    with guard.delegated_phase():
        manifest = H.read_board_manifest()
        return {tag: H.run_boardsim_dev23(df, cube_dir=cube, manifest_full=manifest) for tag, df in scores.items()}


def score_checkpoint(ckpt: Path, cube: Path, molecules: pd.DataFrame, out_pq: Path, workers: int) -> dict[str, Any]:
    """Score the shortlisted development rows with the live scorer (T07 options: per-candidate formula, inferred
    adduct). Candidates come from the dev-only cube copy; query spectra are read with the molecule_id predicate."""
    from concurrent.futures import ProcessPoolExecutor
    import pyarrow as pa
    from pipeline.results.w14_t32_w13c1_v3 import eval_w13c1_v3 as V3  # its pure per-shard scorer only

    t0 = time.time()
    ids = molecules["molecule_id"].astype(str).tolist()
    cands = read_dev_rows(cube / "base_candidates.parquet", ids, columns=[*KEY, "smiles", "in_shortlist"])
    cands = cands[cands["in_shortlist"].astype(bool).to_numpy()].reset_index(drop=True)
    eval_idx = json.loads(assert_safe_path(INPUTS / "evaluation" / "index.json").read_text(encoding="utf-8"))
    spec_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    cols = ["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev"]
    for ds in sorted(molecules["dataset"].astype(str).unique()):
        DC.assert_no_casmi([ds])
        ds_ids = molecules.loc[molecules["dataset"].astype(str) == ds, "molecule_id"].astype(str).tolist()
        sdf = read_dev_rows(Path(eval_idx["datasets"][ds]["dir"]) / "queries" / "up_to_16_spectra.parquet", ds_ids, columns=cols)
        for row in sdf.itertuples(index=False):
            spec_by_pair.setdefault((ds, str(row.molecule_id)), []).append({
                "ms2_mzs": np.asarray(row.ms2_mzs, dtype=np.float32),
                "ms2_normalized_intensities": np.asarray(row.ms2_normalized_intensities, dtype=np.float32),
                "precursor_mz": float(row.precursor_mz), "adduct": str(row.adduct or ""),
                "polarity": str(row.ionization_mode or ""), "collision_energy_ev": row.collision_energy_ev})
    pairs = sorted({(str(d), str(m)) for d, m in zip(cands["dataset"], cands["molecule_id"])})
    n_workers = max(1, min(int(workers), len(pairs)))
    rows_by_pair: dict[tuple[str, str], list[tuple[str, str, str, int, str]]] = {}
    for r in cands.itertuples(index=False):
        rows_by_pair.setdefault((str(r.dataset), str(r.molecule_id)), []).append(
            (str(r.dataset), str(r.molecule_id), str(r.key), int(r.orig_row), str(r.smiles or "")))
    payloads = []
    for sid in range(n_workers):
        sp = pairs[sid::n_workers]
        ms, smi, rk, msp = [], [], [], {}
        for li, pr in enumerate(sp):
            msp[li] = spec_by_pair.get(pr, [])
            for d, m, k, o, sm in rows_by_pair.get(pr, []):
                ms.append(li); smi.append(sm); rk.append((d, m, k, o))
        payloads.append({"shard_id": sid, "ckpt_path": str(ckpt), "pairs": sp, "mol_short": np.asarray(ms, np.int64),
                         "smiles_short": smi, "row_keys": rk, "mol_spectra": msp})
    out_rows: list[tuple] = []
    with ProcessPoolExecutor(max_workers=len(payloads)) as ex:
        for r_sh, _, _ in ex.map(V3._score_shard, payloads):
            out_rows.extend(r_sh)
    df = pd.DataFrame(out_rows, columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"])
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_pq, compression="zstd")
    return {"scores_parquet": str(out_pq), "scores_sha256": sha256_file(out_pq), "n_molecules": len(pairs), "n_rows": len(df),
            "n_nonfinite_h2": int((~np.isfinite(df["h2"])).sum()), "wall_seconds": round(time.time() - t0, 1)}


def health_and_completion(ckpt: Path) -> dict[str, Any]:
    """Gate: the evaluated checkpoint's own record AND its raw/EMA sibling must both exist and pass `model_health`, and
    the run must be complete (`completed`, `global_step == total_steps`)."""
    from pipeline import model_health

    rec_path = Path(str(ckpt).removesuffix(".pt") + ".record.json")
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    sib = rec_path.with_name("last.record.json" if rec_path.name.startswith("last_ema") else "last_ema.record.json")
    out = {"record": str(rec_path), "failures": model_health.check_record(rec),
           "completed": bool(rec.get("completed")) and int(rec.get("global_step", -1)) == int(rec.get("total_steps", -2)),
           "global_step": rec.get("global_step"), "total_steps": rec.get("total_steps"), "rel_l2": rec.get("rel_l2")}
    if sib.is_file():
        srec = json.loads(sib.read_text(encoding="utf-8"))
        out["sibling"] = {"record": str(sib), "failures": model_health.check_record(srec), "rel_l2": srec.get("rel_l2")}
    else:
        out["sibling"] = {"record": str(sib), "failures": ["missing raw/EMA sibling record"], "rel_l2": None}
    out["ok"] = bool(out["completed"] and not out["failures"] and not out["sibling"]["failures"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--scores", type=Path, default=None, help="existing MA-1A dev04 scores parquet (skips scoring)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--skip-boardsim", action="store_true")
    args = ap.parse_args(argv)
    for p in (args.ckpt, args.out_dir, DEV04_CUBE, V2_T07_SCORES_PQ, *([args.scores] if args.scores else [])):
        assert_safe_path(p)
    health = health_and_completion(args.ckpt)
    report: dict[str, Any] = {"ckpt": str(args.ckpt), "ckpt_sha256": sha256_file(args.ckpt), "health": health,
                              "casmi_files_read": 0, "external_check_rows": 0, "sealed_1_3_read": False}
    if not health["ok"]:
        raise SystemExit(f"model health / completion gate failed: {json.dumps(health)[:2000]}")
    WORK.mkdir(parents=True, exist_ok=True)
    from pipeline.results.w15_ma1a_lite.read_guard import ReadGuard

    extra = [args.scores] if args.scores else []
    with ReadGuard(WORK / "eval_read_receipt.json", extra_protected=extra) as guard:
        cube, molecules = build_dev_cube()
        ids = molecules["molecule_id"].astype(str).tolist()
        report["dev_cube"] = {"path": str(cube), "n_molecules": len(molecules)}
        scores_pq = args.scores or WORK / "ma1a_dev04_scores.parquet"
        if args.scores is None:
            report["scoring"] = score_checkpoint(args.ckpt, cube, molecules, scores_pq, args.workers)
        import pyarrow as pa

        ma_scores = read_dev_rows(scores_pq, ids)
        v2_scores = read_dev_rows(V2_T07_SCORES_PQ, ids)
        dev_scores = {"ma1a": WORK / "ma1a_dev_scores.parquet", "v2_t07": WORK / "v2_t07_dev_scores.parquet"}
        for tag, df in (("ma1a", ma_scores), ("v2_t07", v2_scores)):  # the judge hook reads only these filtered copies
            pq.write_table(pa.Table.from_pandas(df, preserve_index=False), dev_scores[tag], compression="zstd")
        short = shortlist_frame(cube, molecules)
        short = attach_scores(short, v2_scores, "v2")
        short = attach_scores(short, ma_scores, "ma1a")
        report["standalone_vs_v2_t07"], short = standalone_reading(short, molecules, n_boot=args.n_boot)
        report["orthogonality"] = orthogonality_reading(cube, short, molecules)
        report["oof_refit_5ch_vs_4ch_local_softmax_linear"] = oof_refit_reading(refit_shortlist_inputs(molecules, short, cube), molecules,
                                                                                n_boot=args.n_boot)
        if not args.skip_judge:
            report["judge_dev04_full_stack_vs_wave_d_s4_t1a"] = {tag: judge_reading(cube, pth, tag, WORK, guard)
                                                                  for tag, pth in dev_scores.items()}
        if not args.skip_boardsim:
            bs = boardsim_reading({"ma1a": ma_scores, "v2_t07": v2_scores}, cube, guard)
            report["boardsim_dev_2_3"] = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in bs.items()}
    report["read_receipt"] = {"path": str(WORK / "eval_read_receipt.json"), "protected_reads": len(guard.records),
                              "denied": guard.denied}
    out = args.out_dir / "eval_ma1a_dev04.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8")
    log(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
