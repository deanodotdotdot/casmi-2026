"""The shared novelty diagnostics (the common brief, "Shared novelty diagnostics") and the panel's composition
(experiment 1, step 4). Exposure-free: structures and masks only.

Per molecule (its metric key's representative SMILES; Morgan radius 2, 2,048 bits, predict.scorers.analogue's
generator, which ignores stereochemistry):
  nn_lib         the largest Tanimoto to a library structure (a library metric key: the pool's in_library rows) the view
                 leaves visible; the molecule itself and its aliases are hidden by every view
  nn_poolA       the largest Tanimoto to a tier-A pool row the view leaves visible (no mass restriction)
  scaffold_seen  whether its generic Murcko scaffold is the generic scaffold of a visible library structure; acyclic
                 structures are their own category ("acyclic")
Bins [0, 0.3), [0.3, 0.5), [0.5, 0.7), [0.7, 0.85), [0.85, 1.0] and medians, per group: the panel (all, dev, strata)
under asof and exact, and tier 1's dev groups (would-be A, B, 3) under tier 1's standard class-3 condition.

  .venv/bin/python -I benchmark/class3_temporal/novelty.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark.class3_temporal import BENCH, BUILD, EXP1, POOL  # noqa: E402

BINS = [0.0, 0.3, 0.5, 0.7, 0.85, 1.0000001]
BIN_LABELS = ["[0,0.3)", "[0.3,0.5)", "[0.5,0.7)", "[0.7,0.85)", "[0.85,1.0]"]
WORDS = 32  # 2,048 bits as uint64


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------- fingerprints

def _fp_chunk(smiles: list[str]) -> bytes:
    from predict.scorers.analogue import FP_BITS, fingerprint
    out = np.zeros((len(smiles), FP_BITS // 8), np.uint8)
    for i, s in enumerate(smiles):
        f = fingerprint(s)
        if f is not None:
            out[i] = f
    return out.tobytes()


def fingerprints(smiles: list[str], processes: int) -> np.ndarray:
    """(n, WORDS) uint64 Morgan fingerprints (zeros where RDKit cannot read the SMILES)."""
    chunks = [smiles[i:i + 5000] for i in range(0, len(smiles), 5000)]
    with get_context("spawn").Pool(processes) as pool:
        parts = pool.map(_fp_chunk, chunks)
    return np.frombuffer(b"".join(parts), np.uint8).reshape(len(smiles), -1).view(np.uint64).copy()


def tier_a(processes: int) -> tuple[pd.DataFrame, np.ndarray]:
    """The pool's tier-A rows (molecule_key, smiles, exact_mass, cid, in_coconut, in_library) and their fingerprints,
    cached in build/class3_temporal/."""
    tp, fp = BUILD / "tierA.parquet", BUILD / "tierA_fp.npy"
    if not tp.exists() or not fp.exists():
        import pyarrow.dataset as ds
        t0 = time.time()
        t = ds.dataset(POOL).to_table(columns=["molecule_key", "smiles", "exact_mass", "cid", "in_coconut", "in_library", "tier"],
                                      filter=ds.field("tier") == "A").drop(["tier"]).to_pandas()
        F = fingerprints(t["smiles"].tolist(), processes)
        t.to_parquet(tp, index=False)
        np.save(fp, F)
        log(f"tier A: {len(t):,} rows fingerprinted ({time.time() - t0:.0f} s)")
    return pd.read_parquet(tp), np.load(fp, mmap_mode="r")


def _scaffold_chunk(smiles: list[str]) -> list:
    from benchmark.class3_temporal.panel import generic_scaffold
    return [generic_scaffold(s) for s in smiles]


def library_scaffolds(lib: pd.DataFrame, processes: int) -> np.ndarray:
    """The generic Murcko scaffold of every library structure (tier-A in_library rows, in `lib`'s order), cached."""
    path = BUILD / "library_scaffolds.parquet"
    if path.exists():
        d = pd.read_parquet(path)
        if len(d) == len(lib) and (d["molecule_key"].to_numpy() == lib["molecule_key"].to_numpy()).all():
            return d["scaffold"].to_numpy(object)
    sm = lib["smiles"].tolist()
    chunks = [sm[i:i + 2000] for i in range(0, len(sm), 2000)]
    with get_context("spawn").Pool(processes) as pool:
        parts = pool.map(_scaffold_chunk, chunks)
    sc = np.array([s for p in parts for s in p], dtype=object)
    pd.DataFrame({"molecule_key": lib["molecule_key"].to_numpy(), "scaffold": sc}).to_parquet(path, index=False)
    return sc


# ----------------------------------------------------------------------------------------------------- the kernel

def _kernel():
    import numba

    @numba.njit(inline="always")
    def pop(x):
        x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
        x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
        x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)

    @numba.njit(parallel=True, nogil=True)
    def max_tan(Q, B, vis, skip):
        nq, nb, w = Q.shape[0], B.shape[0], Q.shape[1]
        ns = skip.shape[1]
        popb = np.zeros(nb, np.int64)
        for j in numba.prange(nb):
            s = 0
            for k in range(w):
                s += pop(B[j, k])
            popb[j] = s
        best = np.full(nq, np.nan)
        arg = np.full(nq, -1, np.int64)
        for i in numba.prange(nq):
            pa = 0
            for k in range(w):
                pa += pop(Q[i, k])
            b, bj = -1.0, -1
            for j in range(nb):
                if not vis[j]:
                    continue
                own = False
                for s in range(ns):
                    if skip[i, s] == j:
                        own = True
                if own:
                    continue
                inter = 0
                for k in range(w):
                    inter += pop(Q[i, k] & B[j, k])
                u = pa + popb[j] - inter
                t = inter / u if u > 0 else 0.0
                if t > b:
                    b, bj = t, j
            if bj >= 0:
                best[i], arg[i] = b, bj
        return best, arg

    return max_tan


_MAX_TAN = None


def max_tanimoto(Q: np.ndarray, B: np.ndarray, visible: np.ndarray, skip: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(nq,) the largest Tanimoto of each query fingerprint to the visible rows of B, and the row (-1 when none);
    `skip` (nq, s) holds rows of B each query leaves out (its own keys; -1 pads)."""
    global _MAX_TAN
    if _MAX_TAN is None:
        _MAX_TAN = _kernel()
    if skip is None:
        skip = np.full((len(Q), 1), -1, np.int64)
    return _MAX_TAN(np.ascontiguousarray(Q, np.uint64), np.ascontiguousarray(B, np.uint64), np.ascontiguousarray(visible, np.bool_),
                    np.ascontiguousarray(skip, np.int64))


def skip_rows(own: list, row_of: dict) -> np.ndarray:
    """(n, s) the rows (of a table whose key -> row map is `row_of`) of each molecule's own keys, -1 padded."""
    rows = [[row_of[k] for k in o if k in row_of] for o in own]
    width = max(1, max((len(r) for r in rows), default=1))
    out = np.full((len(rows), width), -1, np.int64)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


# ------------------------------------------------------------------------------------------------ the diagnostics

def diagnostics(view, mols: pd.DataFrame, A: pd.DataFrame, FA: np.ndarray, lib_rows: np.ndarray, lib_scaf: np.ndarray, processes: int,
                own: list | None = None) -> pd.DataFrame:
    """Per molecule of `mols` (molecule_key, smiles): nn_lib, nn_poolA (with the neighbours' keys), scaffold,
    scaffold_seen under `view`, each molecule's own keys (`own`: its metric key and aliases; default its key) left out."""
    from collections import Counter
    own = own if own is not None else [frozenset([k]) for k in mols["molecule_key"]]
    from benchmark.class3_temporal.panel import generic_scaffold
    Q = fingerprints(mols["smiles"].tolist(), min(processes, max(1, len(mols) // 200 + 1)))
    keys = A["molecule_key"].to_numpy(object)
    vis_a = ~view.pool_hidden(keys, A["cid"].to_numpy(), A["in_coconut"].to_numpy())
    lib_keys = keys[lib_rows]
    vis_lib = ~np.fromiter((k in view.library_hidden for k in lib_keys), bool, len(lib_keys))
    FL = np.asarray(FA[lib_rows])
    t0 = time.time()
    lib_row_of = {k: i for i, k in enumerate(lib_keys)}
    a_row_of = {k: i for i, k in enumerate(keys)}
    nl, al = max_tanimoto(Q, FL, vis_lib, skip_rows(own, lib_row_of))
    na, aa = max_tanimoto(Q, np.asarray(FA), vis_a, skip_rows(own, a_row_of))
    count = Counter(lib_scaf[vis_lib])
    own_scaf = [Counter(lib_scaf[lib_row_of[k]] for k in o if k in lib_row_of and vis_lib[lib_row_of[k]]) for o in own]
    sc = [generic_scaffold(s) for s in mols["smiles"]]
    seen = [s is not None and s != "" and count.get(s, 0) - c.get(s, 0) > 0 for s, c in zip(sc, own_scaf)]
    out = mols[["molecule_key"]].copy()
    out["nn_lib"], out["nn_lib_key"] = nl, [lib_keys[j] if j >= 0 else None for j in al]
    out["nn_poolA"], out["nn_poolA_key"] = na, [keys[j] if j >= 0 else None for j in aa]
    out["scaffold"] = sc
    out["scaffold_seen"] = ["acyclic" if s == "" else ("unreadable" if s is None else ("seen" if z else "unseen")) for s, z in zip(sc, seen)]
    log(f"{view.name}: {len(mols):,} molecules; visible library {int(vis_lib.sum()):,}, visible tier A {int(vis_a.sum()):,} ({time.time() - t0:.0f} s)")
    return out


def summary(d: pd.DataFrame) -> dict:
    out = {"n": int(len(d))}
    for c in ("nn_lib", "nn_poolA"):
        v = d[c].to_numpy(float)
        v = v[np.isfinite(v)]
        h = np.histogram(v, BINS)[0]
        out[c] = {"median": round(float(np.median(v)), 4) if len(v) else None, "bins": dict(zip(BIN_LABELS, h.tolist())),
                  "shares": dict(zip(BIN_LABELS, np.round(h / max(1, len(v)), 4).tolist()))}
    vc = d["scaffold_seen"].value_counts()
    out["scaffold_seen"] = {k: int(vc.get(k, 0)) for k in ("seen", "unseen", "acyclic", "unreadable")}
    ring = out["scaffold_seen"]["seen"] + out["scaffold_seen"]["unseen"]
    out["scaffold_seen"]["seen_share_of_ring_systems"] = round(out["scaffold_seen"]["seen"] / ring, 4) if ring else None
    return out


def composition(p: pd.DataFrame) -> dict:
    """The panel's composition: mass, query adducts, query instruments, source, strata."""
    m = p["exact_mass"].to_numpy(float)
    q = p.explode(["query_adducts", "query_instruments"])
    return {"n": int(len(p)), "mass": {"min": round(float(m.min()), 1), "p10": round(float(np.percentile(m, 10)), 1), "median": round(float(np.median(m)), 1),
                                        "p90": round(float(np.percentile(m, 90)), 1), "max": round(float(m.max()), 1), "below_348": int((m < 348).sum())},
            "query_spectra": int(len(q)), "spectra_per_molecule_median": float(p["query_observation_keys"].map(len).median()),
            "query_adducts": q["query_adducts"].value_counts().to_dict(), "query_instruments": q["query_instruments"].value_counts().to_dict(),
            "source": p["source"].value_counts().to_dict(),
            "strata": {c: int(p[c].sum()) for c in ("np_like", "timstof", "documented", "multiplex", "enveda180", "headline", "tier1", "tier2")},
            "exposure": {"ranker_training_positive_possible": int(p["exposure"].map(lambda e: e["ranker_training_positive_possible"]).sum()),
                         "in_exclude_keys": int(p["exposure"].map(lambda e: e["in_exclude_keys"]).sum()),
                         "in_competition_train": int(p["exposure"].map(lambda e: e["in_competition_train"]).sum())}}


STRATA = {"all": None, "headline": "headline", "np_like": "np_like", "not_np_like": "~np_like", "timstof": "timstof", "not_timstof": "~timstof",
          "documented": "documented", "undocumented": "~documented", "multiplex": "multiplex", "not_multiplex": "~multiplex", "enveda180": "enveda180",
          "not_enveda180": "~enveda180", "tier1": "tier1"}


def stratum_mask(p: pd.DataFrame, expr: str | None) -> np.ndarray:
    if expr is None:
        return np.ones(len(p), bool)
    neg = expr.startswith("~")
    v = p[expr.lstrip("~")].to_numpy(bool)
    return ~v if neg else v


def main() -> None:
    from benchmark.class3_temporal.panel import load_panel
    from benchmark.class3_temporal.views import panel_views, tier1_class3_view
    from rankers.common import answers
    from rankers.realistic import dev_mask
    processes = len(os.sched_getaffinity(0))
    t0 = time.time()
    A, FA = tier_a(processes)
    lib_rows = np.flatnonzero(A["in_library"].to_numpy())
    lib_scaf = library_scaffolds(A.iloc[lib_rows], processes)
    panel = load_panel()
    p = pd.DataFrame(panel["molecules"])
    views = panel_views(panel)
    per, rec = {}, {"panel_sha256": json.loads((EXP1 / "panel_manifest.json").read_text())["sha256"], "T": panel["T"], "groups": {}}
    p = p[p["split"] == "dev"].reset_index(drop=True)  # the dev part only: the confirmation part is never read
    from benchmark.class3_temporal.views import own_keys
    own = [own_keys(m) for m in p.to_dict("records")]
    for name, v in views.items():
        d = diagnostics(v, p[["molecule_key", "smiles"]], A, FA, lib_rows, lib_scaf, processes, own)
        per[name] = d
        for s, expr in STRATA.items():
            m = stratum_mask(p, expr)
            if m.sum():
                rec["groups"][f"panel dev {s} / {name}"] = summary(d[m])
    ans = pd.read_parquet(BENCH / "tier1_answers.parquet", columns=["molecule_id", "molecule_key", "smiles"])
    ans["molecule_id"] = ans["molecule_id"].astype(str)
    ans = ans[dev_mask(ans["molecule_id"].to_numpy())].reset_index(drop=True)  # the dev set; the final slice is never read
    wb = answers(1)["would_be"].reindex(ans["molecule_id"]).to_numpy()
    d1 = diagnostics(tier1_class3_view(), ans[["molecule_key", "smiles"]], A, FA, lib_rows, lib_scaf, processes)
    d1.insert(0, "molecule_id", ans["molecule_id"].to_numpy())
    d1["would_be"] = wb
    for g in ("A", "B", "3"):
        rec["groups"][f"tier-1 dev would-be {g} / t1c3"] = summary(d1[d1["would_be"] == g])
    rec["groups"]["tier-1 dev all / t1c3"] = summary(d1)
    from benchmark.class3_temporal import ROOT
    np_ids = set(json.loads((ROOT / "suites" / "competition-natural-products-v1.json").read_text())["molecule_ids"])
    rec["groups"]["NP panel (competition-natural-products-v1, dev members) / t1c3"] = summary(d1[d1["molecule_id"].isin(np_ids)])
    rec["composition"] = {"dev": composition(p), "dev headline": composition(p[p["headline"]])}
    rec["seconds"] = round(time.time() - t0, 1)
    out = pd.concat([per["asof"].add_suffix("_asof").rename(columns={"molecule_key_asof": "molecule_key"})]
                    + [per[v].drop(columns=["molecule_key", "scaffold"]).add_suffix(f"_{v}") for v in ("exact", "loo")], axis=1)
    out.insert(1, "split", p["split"].to_numpy())
    out.to_csv(EXP1 / "novelty_panel.csv", index=False)
    d1.to_csv(BUILD / "novelty_tier1_dev.csv", index=False)
    (EXP1 / "novelty.json").write_text(json.dumps(rec, indent=1) + "\n")
    log(f"wrote novelty.json ({rec['seconds']} s)")


if __name__ == "__main__":
    main()
