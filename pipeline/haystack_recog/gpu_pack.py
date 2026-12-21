"""Deliverable 4a: Build the zero-answer-label 0.494 Stage-2 GPU verifier pack & run 2-query CPU smoke.

Modeled directly on Track Z7's audited `pipeline/verifier_union/verifier_pack.py`:
  - Uses production `pipeline.c3_placer.gpu_score.remote_main` (GLACIER v2, FLARE v1 + v2, W13-C1 v2,
    2-seed F7-AnaCross, ens4, ICEBERG backfill) — zero edits to production code!
  - Zero answer labels uploaded (`contains_answers: false`, strips `is_truth`, `source`, `is_adversarial_regio`,
    `tanimoto_to_truth`, etc. from `manifest.parquet`; joined back locally by `(dataset, molecule_id, key)`).
  - Strict 4-way tautomer-safe `T < 0.72` Class 3B exclusion for F7-AnaCross using Z7's precomputed
    `ref_structs_taut_fp.npy` (verifying 0 excluded-relative leaks).
  - Zero-collision parity rows (`known_w13c1` + `reach_spectral` from Big 1C, strictly disjoint from pool keys).
  - Optional 20-query spectrum-blind control rows (permuted spectra under synthetic `blind__<mid>` IDs, label-free).

Usage:
    nice -n 10 .venv/bin/python -I pipeline/haystack_recog/gpu_pack.py --anacross --ref-taut
    nice -n 10 .venv/bin/python -I pipeline/haystack_recog/gpu_pack.py --limit 2 --max-decoys-per-query 10 --parity-n 20 --anacross --ref-taut --tag _smoke --pack build/w16_haystack_recog/haystack_smoke_pack --uploads build/w16_haystack_recog/haystack_smoke_uploads.json
    nice -n 10 .venv/bin/python -I pipeline/haystack_recog/gpu_pack.py --local-smoke --tag _smoke --pack build/w16_haystack_recog/haystack_smoke_pack
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.haystack_recog import common as C  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

SCHEMA = "w16_haystack_recog_pack/v1"
PACK_DEFAULT = C.WORK / "haystack_gpu_pack"
UPLOADS_DEFAULT = C.WORK / "haystack_uploads.json"
STAGES = ("w13c1", "spectral", "anacross")
PARITY_N_DEFAULT = 150
BLIND_N_QUERIES_DEFAULT = 20
BLIND_DECOYS_PER_QUERY = 50

SPEC_COLS = [
    "molecule_id",
    "spectrum_id",
    "ms2_mzs",
    "ms2_normalized_intensities",
    "adduct",
    "ionization_mode",
    "instrument_type",
    "precursor_mz",
    "collision_energy_ev",
]
FORBIDDEN_LABEL_COLS = frozenset(
    {"is_truth", "is_answer", "answer", "truth", "answer_ckey", "truth_smiles", "is_adversarial_regio", "tanimoto_to_truth"}
)


def flat_name(dest: str) -> str:
    return "c3up__" + dest.replace("/", "__")


def spectra16_path(ds: str) -> Path | None:
    from pipeline.evaluation import catalog

    try:
        p = Path(catalog.entry(ds)["dir"]) / "queries" / "up_to_16_spectra.parquet"
    except (KeyError, ValueError, FileNotFoundError):
        return None
    return p if p.is_file() else None


def write_spectra_subset(
    src: Path,
    ids: list[str],
    dst: Path,
    blind_remap: dict[str, str] | None = None,
) -> None:
    """Write spectra subset for `ids`, optionally appending synthetic `blind__<target_mid>` rows
    copied from a deranged donor molecule_id (`blind_remap[donor_mid] = 'blind__<target_mid>'`)."""
    names = set(pq.read_schema(src).names)
    cols = [c for c in SPEC_COLS if c in names]
    all_needed = sorted(set(ids) | (set(blind_remap.keys()) if blind_remap else set()))
    tbl = pq.read_table(src, columns=cols, filters=[("molecule_id", "in", all_needed)])
    df = tbl.to_pandas()

    parts = [df[df["molecule_id"].astype(str).isin(set(ids))]]
    if blind_remap:
        for donor_mid, blind_mid in sorted(blind_remap.items()):
            sub = df[df["molecule_id"].astype(str) == donor_mid].copy()
            if len(sub):
                sub["molecule_id"] = blind_mid
                parts.append(sub)
    out_df = pd.concat(parts, ignore_index=True) if parts else df.iloc[:0]
    pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), dst)


def row_ident(df: pd.DataFrame) -> list[tuple[str, str, str]]:
    return list(zip(df["dataset"].astype(str), df["molecule_id"].astype(str), df["key"].astype(str)))


def build_parity_rows(
    mids: set[str],
    truth_keys_by_mid: dict[str, set[str]],
    exclude: set[tuple[str, str, str]],
    n: int = PARITY_N_DEFAULT,
    seed: int = 0,
) -> pd.DataFrame:
    """Known W13-C1 (T07 cache, shortlisted rows only) and one-hop Stage-2 spectral parity rows from Big 1C.
    Strictly excludes every `(dataset, molecule_id, key)` in `exclude` (the haystack pool) and every answer key."""
    if n <= 0 or not mids:
        return pd.DataFrame()
    c = pq.read_table(
        C.PLACER_CANDS,
        columns=[
            "episode_id",
            "dataset",
            "molecule_id",
            "key",
            "smiles",
            "formula_key",
            "source",
            "is_novel",
            "is_truth",
            "w13c1_h2",
            "glacier_v2",
            "flare_v1",
            "flare_v2",
        ],
        filters=[("molecule_id", "in", sorted(mids))],
    ).to_pandas()
    c = c[c["episode_id"].astype(str).str.endswith(":" + C.CONDITION) & ~c["is_truth"].astype(bool)]
    c = c[
        np.array(
            [str(k) not in truth_keys_by_mid.get(str(m), set()) for m, k in zip(c["molecule_id"], c["key"])],
            dtype=bool,
        )
    ]
    taken = set(exclude)
    c = c[np.array([t not in taken for t in row_ident(c)], dtype=bool)]
    rng = np.random.default_rng(seed)
    out = []

    base = pq.read_table(
        C.DEV04_BASE_CANDS_PATH,
        columns=["dataset", "molecule_id", "key", "in_shortlist"],
        filters=[("molecule_id", "in", sorted(mids))],
    ).to_pandas()
    sl = set(
        map(
            tuple,
            base.loc[base["in_shortlist"].astype(bool), ["dataset", "molecule_id", "key"]].astype(str).to_numpy(),
        )
    )

    kn = c[~c["is_novel"].astype(bool) & np.isfinite(pd.to_numeric(c["w13c1_h2"], errors="coerce"))]
    kn = kn[
        np.array([(str(d), str(m), str(k)) in sl for d, m, k in zip(kn["dataset"], kn["molecule_id"], kn["key"])], dtype=bool)
    ].drop_duplicates(["dataset", "molecule_id", "key"])
    if len(kn):
        kn = kn.iloc[rng.choice(len(kn), size=min(n, len(kn)), replace=False)]
        taken |= set(row_ident(kn))
        out.append(
            pd.DataFrame(
                {
                    "dataset": kn["dataset"].astype(str),
                    "molecule_id": kn["molecule_id"].astype(str),
                    "key": kn["key"].astype(str),
                    "smiles": kn["smiles"].astype(str),
                    "formula_key": kn["formula_key"].astype("int64"),
                    "source": "known",
                    "need_spectral": False,
                    "need_w13c1": True,
                    "parity_kind": "known_w13c1",
                    "ref_w13c1_h2": kn["w13c1_h2"].astype(float),
                }
            )
        )

    r1 = c[c["source"] == "reach1hop"].drop_duplicates(["dataset", "molecule_id", "key"])
    r1 = r1[np.array([t not in taken for t in row_ident(r1)], dtype=bool)]
    ok = np.ones(len(r1), dtype=bool)
    for col in ("glacier_v2", "flare_v1", "flare_v2"):
        ok &= np.isfinite(pd.to_numeric(r1[col], errors="coerce").to_numpy(np.float64))
    r1 = r1[ok]
    if len(r1):
        r1 = r1.iloc[rng.choice(len(r1), size=min(n, len(r1)), replace=False)]
        out.append(
            pd.DataFrame(
                {
                    "dataset": r1["dataset"].astype(str),
                    "molecule_id": r1["molecule_id"].astype(str),
                    "key": r1["key"].astype(str),
                    "smiles": r1["smiles"].astype(str),
                    "formula_key": r1["formula_key"].astype("int64"),
                    "source": "reach1hop",
                    "need_spectral": True,
                    "need_w13c1": False,
                    "parity_kind": "reach_spectral",
                    **{f"ref_{col}": r1[col].astype(float) for col in ("glacier_v2", "flare_v1", "flare_v2")},
                }
            )
        )
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def ref_taut_excluded_names(
    answer_forms: dict[tuple[str, str], list[str]],
    tau: float = C.TAU,
    ref_taut_fp_path: Path = C.REF_STRUCTS_TAUT_FP_PATH,
) -> dict[tuple[str, str], set[str]]:
    """4-way tautomer-safe Class 3B reference exclusion using precomputed `ref_structs_taut_fp.npy`."""
    rs = pq.read_table(C.REF_STRUCTS_PATH, columns=["key", "ik14"]).to_pandas()
    fp = np.load(ref_taut_fp_path)
    if len(fp) != len(rs):
        raise ValueError(f"{ref_taut_fp_path.name} has {len(fp)} rows, ref_structs has {len(rs)}")
    out: dict[tuple[str, str], set[str]] = {}
    for k, forms in answer_forms.items():
        t_max = np.zeros(len(rs), dtype=np.float64)
        for s in forms:
            qf = C.packed_morgan2048(s)
            if qf is not None:
                np.maximum(t_max, C.tanimoto_packed(fp, qf), out=t_max)
        rows = np.flatnonzero(t_max >= tau)
        out[k] = {str(x) for x in rs["key"].to_numpy()[rows]} | {str(x) for x in rs["ik14"].to_numpy()[rows] if x}
    return out


def build_pack(a: argparse.Namespace) -> dict[str, Any]:
    from pipeline.c3_placer import gpu_score as G
    from pipeline.evaluation import dev04_cube as DC

    t0 = time.time()
    cohort = pd.read_parquet(a.cohort)
    pool = pd.read_parquet(a.pool)

    # Full-cohort parity pool mids (before --limit) so smoke packs still carry parity rows
    all_mids = set(cohort["molecule_id"].astype(str))
    truth_keys_by_mid = {str(m): {str(k)} for m, k in zip(cohort["molecule_id"], cohort["truth_key"])}

    if a.limit > 0:
        keep_qids = sorted(cohort["query_id"].unique())[: a.limit]
        cohort = cohort[cohort["query_id"].isin(keep_qids)].copy()
        pool = pool[pool["query_id"].isin(keep_qids)].copy()

    if a.max_decoys_per_query > 0:
        # Subsample decoys for fast CPU smoke while keeping truth + up to max_decoys realistic + up to 5 adv_regio
        kept_parts = []
        for _, g in pool.groupby("query_id", sort=True):
            t_part = g[g["is_truth"].astype(bool)]
            r_part = g[(~g["is_truth"].astype(bool)) & (~g["is_adversarial_regio"].astype(bool))].head(a.max_decoys_per_query)
            a_part = g[g["is_adversarial_regio"].astype(bool)].head(min(5, a.max_decoys_per_query))
            kept_parts.append(pd.concat([t_part, r_part, a_part], ignore_index=True))
        pool = pd.concat(kept_parts, ignore_index=True)

    # Build label-free manifest rows for the haystack pool
    man_pool = pd.DataFrame(
        {
            "dataset": pool["dataset"].astype(str),
            "molecule_id": pool["molecule_id"].astype(str),
            "key": pool["key"].astype(str),
            "smiles": pool["smiles"].astype(str),
            "formula_key": pool["formula_key"].astype("int64"),
            "source": "haystack",  # label-free: never exposes truth vs decoy vs adv_regio!
            "need_spectral": True,
            "need_w13c1": True,
            "parity_kind": "",
        }
    ).drop_duplicates(["dataset", "molecule_id", "key"])

    # Optional 20-query spectrum-blind control subset inside the same run (label-free!)
    blind_remap_by_ds: dict[str, dict[str, str]] = {}
    blind_meta: list[dict[str, Any]] = []
    man_blind = pd.DataFrame()
    if a.blind_n > 0 and len(cohort) >= 2:
        rng_b = np.random.default_rng(C.DEFAULT_SEED + 999)
        # Pick up to blind_n queries within the largest dataset so donor spectra come from the same dataset
        main_ds = cohort["dataset"].value_counts().index[0]
        ds_q = cohort[cohort["dataset"] == main_ds].sort_values("query_id")
        n_b = min(int(a.blind_n), len(ds_q))
        if n_b >= 2:
            chosen = ds_q.iloc[rng_b.choice(len(ds_q), size=n_b, replace=False)].sort_values("query_id")
            mids_b = chosen["molecule_id"].astype(str).tolist()
            qids_b = chosen["query_id"].astype(int).tolist()
            # Cyclic derangement: donor = mids_b[(i+1) % n_b]
            donors = mids_b[1:] + mids_b[:1]
            remap = {donor: f"blind__{target}" for target, donor in zip(mids_b, donors)}
            blind_remap_by_ds[str(main_ds)] = remap
            blind_parts = []
            for qid, target_mid, donor_mid in zip(qids_b, mids_b, donors):
                g = pool[pool["query_id"] == qid]
                t_r = g[g["is_truth"].astype(bool)]
                d_r = g[(~g["is_truth"].astype(bool)) & (~g["is_adversarial_regio"].astype(bool))].head(BLIND_DECOYS_PER_QUERY)
                sub = pd.concat([t_r, d_r], ignore_index=True)
                blind_parts.append(
                    pd.DataFrame(
                        {
                            "dataset": str(main_ds),
                            "molecule_id": f"blind__{target_mid}",
                            "key": sub["key"].astype(str),
                            "smiles": sub["smiles"].astype(str),
                            "formula_key": sub["formula_key"].astype("int64"),
                            "source": "haystack",
                            "need_spectral": True,
                            "need_w13c1": True,
                            "parity_kind": "",
                        }
                    )
                )
                blind_meta.append({"query_id": qid, "dataset": str(main_ds), "target_mid": target_mid, "donor_mid": donor_mid, "blind_mid": f"blind__{target_mid}"})
            man_blind = pd.concat(blind_parts, ignore_index=True).drop_duplicates(["dataset", "molecule_id", "key"])

    pool_ids = set(row_ident(man_pool)) | (set(row_ident(man_blind)) if len(man_blind) else set())
    par = build_parity_rows(all_mids, truth_keys_by_mid, exclude=pool_ids, n=a.parity_n) if a.parity_n > 0 else pd.DataFrame()

    man_parts = [man_pool]
    if len(man_blind):
        man_parts.append(man_blind)
    if len(par):
        man_parts.append(par)
    man = pd.concat(man_parts, ignore_index=True)

    # Zero-collision & zero-label assertions
    dup = man.duplicated(["dataset", "molecule_id", "key"], keep=False)
    if dup.any():
        raise SystemExit(f"Manifest key collision: {int(dup.sum())} duplicate (dataset, molecule_id, key) rows!")
    leaked_cols = FORBIDDEN_LABEL_COLS & set(man.columns)
    if leaked_cols:
        raise SystemExit(f"Manifest carries forbidden label columns: {sorted(leaked_cols)}")

    pack = Path(a.pack)
    if pack.exists():
        shutil.rmtree(pack)
    (pack / "spectra").mkdir(parents=True)
    man.to_parquet(pack / "manifest.parquet", index=False)

    # Save local-only blind control map (never uploaded inside pack/)
    if blind_meta:
        C.dump_json(pack.parent / f"blind_control_map{a.tag}.json", blind_meta)

    spectra3, spectra16 = {}, {}
    for ds in sorted(set(man["dataset"].astype(str))):
        ids = sorted({m for m in man.loc[man["dataset"] == ds, "molecule_id"].astype(str) if not m.startswith("blind__")})
        remap = blind_remap_by_ds.get(ds)
        write_spectra_subset(DC._spectra_parquet_for(ds), ids, pack / "spectra" / f"{ds}_up3.parquet", blind_remap=remap)
        spectra3[ds] = f"spectra/{ds}_up3.parquet"
        p16 = spectra16_path(ds)
        if p16 is not None:
            write_spectra_subset(p16, ids, pack / "spectra" / f"{ds}_up16.parquet", blind_remap=remap)
            spectra16[ds] = f"spectra/{ds}_up16.parquet"
        else:
            spectra16[ds] = spectra3[ds]

    # Build F7-AnaCross bundle with strict 4-way tautomer-safe T < 0.72 Class 3B exclusion
    bundles: list[str] = []
    ana_info: dict[str, Any] | None = None
    if a.anacross:
        from pipeline.c3_placer import anacross_pack as AP

        ep = pd.DataFrame(
            {
                "episode_id": cohort["dataset"].astype(str) + ":" + cohort["molecule_id"].astype(str) + ":" + C.CONDITION,
                "dataset": cohort["dataset"].astype(str),
                "molecule_id": cohort["molecule_id"].astype(str),
                "condition": C.CONDITION,
                "query_id": cohort["query_id"].astype(int),
                "truth_json": [json.dumps([str(k)]) for k in cohort["truth_key"]],
                "excluded_json": "[]",
            }
        )
        ep_map = dict(zip(ep["query_id"], ep["episode_id"]))
        cands_ep = pool.assign(episode_id=pool["query_id"].map(ep_map))
        forms = {
            (str(d), str(m)): C.tautomer_forms([str(s)])
            for d, m, s in zip(cohort["dataset"], cohort["molecule_id"], cohort["truth_smiles_canon"])
        }
        if any(not v for v in forms.values()):
            raise SystemExit("A Class 3B molecule has no parsable answer form")
        if a.ref_taut:
            extra = ref_taut_excluded_names(forms, tau=C.TAU)
            ep["excluded_json"] = [
                json.dumps(sorted(extra.get((d, m), set()))) for d, m in zip(ep["dataset"], ep["molecule_id"])
            ]

        mids_cur = sorted(set(cohort["molecule_id"].astype(str)))
        base = pq.read_table(
            C.DEV04_BASE_CANDS_PATH,
            columns=["dataset", "molecule_id", "key", "in_shortlist"],
            filters=[("molecule_id", "in", mids_cur)],
        ).to_pandas()
        sl = {
            k: set(v.loc[v["in_shortlist"].astype(bool), "key"].astype(str))
            for k, v in base.groupby(["dataset", "molecule_id"])
        }
        hides = {}
        for ds in ep["dataset"].unique():
            hp = INPUTS / "evaluation_runs" / str(ds) / "up_to_3_spectra" / "hide_noref.parquet"
            if hp.is_file():
                hides[(str(ds), "noref")] = hp

        ana_info = AP.pack(
            ep,
            cands_ep,
            shortlist_keys=sl,
            answer_smiles=forms,
            spectra_of={d: pack / p for d, p in spectra3.items()},
            hide_of=hides,
            stem=pack / "anacross_sets",
            n_proc=min(4, int(a.processes)),
            ref_structs=C.REF_STRUCTS_PATH,
            ref_meta=C.REF_META_PATH,
            log=C.log,
        )
        # Keep recon.json strictly local (never uploaded to Colab!)
        shutil.move(str(pack / "anacross_sets.recon.json"), str(pack.parent / f"anacross_sets{a.tag}.recon.json"))
        bundles = ["anacross_sets.npz"]

    stages = [s for s in STAGES if s != "anacross" or bundles]
    rels = [G.W13C1_FILE, *G.SPECTRAL_FILES] + (list(G.ANACROSS_FILES) if bundles else [])
    files = G.file_table(INPUTS, rels)

    plan = {
        "schema": SCHEMA,
        "stages": stages,
        "files": files,
        "spectra3": spectra3,
        "spectra16": spectra16,
        "anacross_bundles": bundles,
        "contains_answers": False,
        "n_queries": int(cohort["query_id"].nunique()),
        "pool_rows": int(len(man_pool)),
        "blind_rows": int(len(man_blind)),
        "manifest_rows": int(len(man)),
        "need_w13c1": int(man["need_w13c1"].sum()),
        "need_spectral": int(man["need_spectral"].sum()),
        "parity_rows": man["parity_kind"].value_counts().to_dict(),
        "anacross": ana_info,
        "ref_taut_exclusion": bool(a.ref_taut),
        "manifest_columns": list(man.columns),
    }
    (pack / "plan.json").write_text(json.dumps(plan, indent=2, default=str) + "\n")

    uploads = []
    for p in sorted(pack.rglob("*")):
        if p.is_file():
            rel = p.relative_to(pack).as_posix()
            uploads.append(
                {
                    "local": str(p),
                    "dest": f"pack/{rel}",
                    "flat": flat_name(f"pack/{rel}"),
                    "bytes": p.stat().st_size,
                    "sha256": G.sha256_file(p),
                }
            )
    for f in files:
        uploads.append(
            {
                "local": str(INPUTS / f["rel"]),
                "dest": f"inputs/{f['rel']}",
                "flat": flat_name(f"inputs/{f['rel']}"),
                "bytes": f["bytes"],
                "sha256": f["sha256"],
            }
        )
    Path(a.uploads).parent.mkdir(parents=True, exist_ok=True)
    Path(a.uploads).write_text(json.dumps(uploads, indent=2) + "\n")

    summ = {
        k: plan[k]
        for k in (
            "n_queries",
            "pool_rows",
            "blind_rows",
            "manifest_rows",
            "need_w13c1",
            "need_spectral",
            "parity_rows",
            "stages",
            "contains_answers",
            "ref_taut_exclusion",
        )
    }
    summ["upload_bytes"] = int(sum(u["bytes"] or 0 for u in uploads))
    summ["n_uploads"] = len(uploads)
    summ["anacross"] = {k: (ana_info or {}).get(k) for k in ("contexts", "jobs", "units", "bundle_digest")}
    summ["seconds"] = round(time.time() - t0, 1)
    C.dump_json(C.RESULTS / f"gpu_pack{a.tag}.json", {**summ, "files": files})
    C.log(f"Built pack {pack.name}: {json.dumps(summ)}")
    return summ


def run_local_smoke(a: argparse.Namespace) -> dict[str, Any]:
    """Run the remote GPU entry point on CPU over the tiny 2-query smoke pack using an isolated
    symlinked INPUTS mirror, then run `analyze_haystack.py` end-to-end at 0.0 CU."""
    import torch

    from pipeline.c3_placer import gpu_score as G
    from pipeline.isomer_rank import virtual_np_stage as VNS

    threads = max(1, min(int(a.processes), C.MAX_CPU_WORKERS))
    torch.set_num_threads(threads)
    pack = Path(a.pack)
    plan = json.loads((pack / "plan.json").read_text())
    mirror = C.WORK / f"smoke_inputs_mirror{a.tag}"
    if mirror.exists():
        shutil.rmtree(mirror)
    for f in plan["files"]:
        dst = mirror / f["rel"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(INPUTS / f["rel"], dst)

    out = C.WORK / f"smoke_out{a.tag}"
    if out.exists():
        shutil.rmtree(out)
    t0 = time.time()

    live = VNS.score_virtual_candidates_live

    def _capped(*args, processes=None, **kw):
        return live(*args, processes=min(int(processes or threads), threads), **kw)

    VNS.score_virtual_candidates_live = _capped
    try:
        G.remote_main(
            [
                "--pack",
                str(pack),
                "--inputs",
                str(mirror),
                "--out",
                str(out),
                "--stages",
                ",".join(plan["stages"]),
                "--device",
                "cpu",
            ]
        )
    finally:
        VNS.score_virtual_candidates_live = live

    st = json.loads((out / "status.json").read_text())
    st["wall_seconds_local"] = round(time.time() - t0, 1)
    st["local_processes"] = threads
    C.dump_json(C.RESULTS / f"cpu_smoke{a.tag}.json", st)
    C.log(f"CPU smoke finished in {st['wall_seconds_local']}s | parity={json.dumps(st.get('parity'))}")
    return st


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cohort", type=Path, default=C.WORK / "queries_100.parquet")
    ap.add_argument("--pool", type=Path, default=C.WORK / "haystack_pool.parquet")
    ap.add_argument("--limit", type=int, default=0, help="first N queries only (for CPU smoke)")
    ap.add_argument("--max-decoys-per-query", type=int, default=0, help="cap decoys per query (for CPU smoke)")
    ap.add_argument("--parity-n", type=int, default=PARITY_N_DEFAULT)
    ap.add_argument("--blind-n", type=int, default=BLIND_N_QUERIES_DEFAULT)
    ap.add_argument("--anacross", action="store_true")
    ap.add_argument("--ref-taut", action="store_true")
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--pack", type=Path, default=PACK_DEFAULT)
    ap.add_argument("--uploads", type=Path, default=UPLOADS_DEFAULT)
    ap.add_argument("--tag", default="")
    ap.add_argument("--local-smoke", action="store_true")
    a = ap.parse_args(argv)
    if a.processes > C.MAX_CPU_WORKERS:
        raise SystemExit(f"processes capped at {C.MAX_CPU_WORKERS}")
    if a.local_smoke:
        st = run_local_smoke(a)
        return 0 if st.get("parity", {}).get("passed") else 1
    build_pack(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
