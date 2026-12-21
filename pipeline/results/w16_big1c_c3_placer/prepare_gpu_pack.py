"""Prepare the scoring pack of the placer's candidate sets (CPU, 0 CU): manifest, spectra subsets, AnaCross bundle,
model-file table with SHA-256, and the flat upload map the Colab launcher uses.

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_big1c_c3_placer/prepare_gpu_pack.py \
        --episodes full [--anacross] [--local-smoke 3]

`--local-smoke N` runs the remote entry point on this machine (CPU) over the first N molecules' rows, with an INPUTS
mirror that holds ONLY the files of the plan (links in the scratch directory), so a missing file fails here, at 0 CU,
and the parity rows are checked before any GPU is requested.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.c3_placer import episodes as EP  # noqa: E402
from pipeline.c3_placer import gpu_score as G  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.w15_ma1a_lite.read_guard import ReadGuard  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_DIR = OUT / "w16_big1c_c3_placer"
SPEC_COLS = ["molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "adduct", "ionization_mode",
             "instrument_type", "precursor_mz", "collision_energy_ev"]


def log(s: str) -> None:
    print(time.strftime("%H:%M:%S"), s, flush=True)


def spectra16_path(ds: str) -> Path | None:
    """The T07 cache's spectra source (`up_to_16_spectra`); None when the dataset has no such file."""
    try:
        p = Path(catalog.entry(ds)["dir"]) / "queries" / "up_to_16_spectra.parquet"
    except (KeyError, ValueError, FileNotFoundError):
        return None
    return p if p.is_file() else None


def write_subset(src: Path, ids: list[str], dst: Path) -> None:
    names = set(pq.read_schema(src).names)
    t = pq.read_table(src, columns=[c for c in SPEC_COLS if c in names], filters=[("molecule_id", "in", ids)])
    pq.write_table(t, dst)


def tautomer_forms(smiles: list[str]) -> list[str]:
    """Each SMILES plus its RDKit canonical tautomer (a 4-hydroxyquinoline answer must also exclude 4-quinolone
    relatives: audit #157, 3b)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(200)
    out: list[str] = []
    for s in smiles:
        if not s:
            continue
        out.append(s)
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        try:
            t = Chem.MolToSmiles(te.Canonicalize(m))
        except Exception:  # noqa: BLE001 - a tautomer failure keeps the given form
            continue
        if t and t not in out:
            out.append(t)
    return out


def answer_smiles_union(q: pd.DataFrame, c: pd.DataFrame, base: pd.DataFrame) -> dict[tuple[str, str], list[str]]:
    """Answer structures per molecule: base_candidates[is_answer] U boardsim primary SMILES U episode answer rows,
    each with its canonical tautomer."""
    acc: dict[tuple[str, str], set[str]] = {}
    for (d, m), g in base[base.is_answer.astype(bool)].groupby(["dataset", "molecule_id"]):
        acc.setdefault((str(d), str(m)), set()).update(g.smiles.astype(str))
    if "primary_smiles" in q.columns:
        for d, m, s in zip(q.dataset, q.molecule_id, q.primary_smiles):
            if isinstance(s, str) and s:
                acc.setdefault((str(d), str(m)), set()).add(s)
    t = c[c.is_truth.astype(bool)]
    for d, m, s in zip(t.dataset, t.molecule_id, t.smiles):
        acc.setdefault((str(d), str(m)), set()).add(str(s))
    return {k: tautomer_forms(sorted(v)) for k, v in acc.items()}


def load_w13c1_outputs(run_out: Path) -> pd.DataFrame:
    """Generated-row W13-C1 scores of an earlier run (parity rows excluded), one row per (dataset, molecule_id, key,
    smiles)."""
    w = pd.concat([pd.read_parquet(f) for f in sorted(Path(run_out, "w13c1").glob("*.parquet"))], ignore_index=True)
    w = w[w["parity_kind"].astype(str) != "known_w13c1"]
    return w.drop_duplicates(["dataset", "molecule_id", "key", "smiles"]).reset_index(drop=True)


def flat_name(dest: str) -> str:
    return "c3up__" + dest.replace("/", "__")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="full")
    ap.add_argument("--stages", default="w13c1,anacross", help="add 'spectral' only when generated rows lack Stage-2 scores")
    ap.add_argument("--anacross", action="store_true", help="build the AnaCross bundle (loads the reference library)")
    ap.add_argument("--local-smoke", type=int, default=0)
    ap.add_argument("--parity-n", type=int, default=200)
    ap.add_argument("--reuse-w13c1", type=Path, default=None,
                    help="out/ dir of an earlier parity-checked run: its generated-row W13-C1 scores are reused")
    a = ap.parse_args(argv)
    pack = OUT_DIR / f"gpu_pack_{a.episodes}"
    if pack.exists():
        shutil.rmtree(pack)  # a stale file (e.g. an old bundle) must never ride along in the upload list
    pack.mkdir(parents=True, exist_ok=True)
    (pack / "spectra").mkdir(exist_ok=True)
    q = pd.read_parquet(OUT_DIR / f"queries_{a.episodes}.parquet")
    c = pd.read_parquet(OUT_DIR / f"cands_{a.episodes}.parquet")
    # The training rows exactly: sources without both sides are dropped BEFORE the manifest and the AnaCross pack
    # (audit #157, 1 and 3b), so no dropped row is scored, uploaded, or present as an AnaCross context node.
    c, sym = EP.check_source_symmetry(q, c)
    q = EP.refresh_query_counts(q, c)
    stages = [s for s in a.stages.split(",") if s]
    if "spectral" in stages and set(c.source) <= {"known", "reach1hop"}:
        log("spectral stage dropped: every kept generated row has Stage-2 cache scores")
        stages = [s for s in stages if s != "spectral"]
    with ReadGuard(HERE / f"pack_{a.episodes}_read_guard.json",
                   extra_protected=[INPUTS / "evaluation_runs", INPUTS / "track2_reach_v2"]) as guard:
        guard.dev_ids = set(q.molecule_id.astype(str))
        kn = c[~c.is_novel.astype(bool)]
        # Known parity rows only from the W13-C1 shortlist: the T07 cache scored the 0.4% off-shortlist known rows
        # in another context (Phase-1 run: one such row differed by 0.055 while GPU == CPU re-score; audit #215, 3).
        slk = pq.read_table(INPUTS / "dev04_cube/base_candidates.parquet",
                            columns=["dataset", "molecule_id", "key", "in_shortlist"],
                            filters=[("molecule_id", "in", sorted(guard.dev_ids))]).to_pandas()
        slk = set(map(tuple, slk.loc[slk.in_shortlist.astype(bool), ["dataset", "molecule_id", "key"]].astype(str).to_numpy()))
        known_w13 = {(d, m, k): float(h) for d, m, k, h in zip(kn.dataset, kn.molecule_id, kn.key, kn.w13c1_h2)
                     if h == h and (str(d), str(m), str(k)) in slk}
        r1 = c[c.source == "reach1hop"]
        reach = {(d, m, k): {"glacier_v2": g, "flare_v1": f1, "flare_v2": f2}
                 for d, m, k, g, f1, f2 in zip(r1.dataset, r1.molecule_id, r1.key, r1.glacier_v2, r1.flare_v1, r1.flare_v2)}
        done: set = set()
        if a.reuse_w13c1:
            prev = load_w13c1_outputs(a.reuse_w13c1)
            done = set(zip(prev.dataset, prev.molecule_id, prev.key, prev.smiles))
        man = G.build_manifest(q, c, known_w13c1=known_w13, reach_cache=reach if "spectral" in stages else None,
                               parity_n=a.parity_n, w13c1_done=done)
        coverage = G.manifest_coverage(c, man)
        man.to_parquet(pack / "manifest.parquet", index=False)
        spectra3, spectra16 = {}, {}
        for ds, g in q.groupby("dataset"):
            ids = sorted(set(g.molecule_id.astype(str)))
            write_subset(DC._spectra_parquet_for(ds), ids, pack / "spectra" / f"{ds}_up3.parquet")
            spectra3[ds] = f"spectra/{ds}_up3.parquet"
            p16 = spectra16_path(ds)
            if p16 is not None:
                write_subset(p16, ids, pack / "spectra" / f"{ds}_up16.parquet")
                spectra16[ds] = f"spectra/{ds}_up16.parquet"
            else:
                spectra16[ds] = spectra3[ds]
        bundles = []
        if a.anacross:
            from pipeline.c3_placer import anacross_pack as AP

            base = pq.read_table(INPUTS / "dev04_cube/base_candidates.parquet",
                                 columns=["dataset", "molecule_id", "key", "smiles", "in_shortlist", "is_answer"],
                                 filters=[("molecule_id", "in", sorted(guard.dev_ids))]).to_pandas()
            sl = {k: set(g.loc[g.in_shortlist.astype(bool), "key"].astype(str)) for k, g in base.groupby(["dataset", "molecule_id"])}
            prim = pq.read_table(INPUTS / "eval_boardsim_ac/timstof_np_expanded.parquet",
                                 filters=[("is_dev04", "==", True), ("fold", "in", ["0", "1", "2", "3", "4"]),
                                          ("molecule_id", "in", sorted(guard.dev_ids))],
                                 columns=["dataset", "molecule_id", "primary_smiles"]).to_pandas()
            qq = q.merge(prim.drop_duplicates(["dataset", "molecule_id"]), on=["dataset", "molecule_id"], how="left")
            ans = answer_smiles_union(qq, c, base)
            missing = sorted(k for k in set(zip(q.dataset, q.molecule_id)) if not ans.get(k))
            if missing:
                raise SystemExit(f"no answer structure for {len(missing)} molecules (Tier 3B exclusion impossible): {missing[:5]}")
            hides = {}
            for ds in q.dataset.unique():
                for mode in ("noref", "twins"):
                    hp = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet"
                    if hp.is_file():
                        hides[(ds, mode)] = hp
            with guard.delegated_phase():  # production readers (hides, reference side) filter to guard.dev_ids
                info = AP.pack(q, c, shortlist_keys=sl, answer_smiles=ans, spectra_of={d: pack / p for d, p in spectra3.items()},
                               hide_of=hides, stem=pack / "anacross_sets", n_proc=4,
                               ref_structs=INPUTS / "orth_anacross/ref_structs_v1.parquet",
                               ref_meta=INPUTS / "orth_anacross/ref_meta.npz", log=log)
            bundles = ["anacross_sets.npz"]
            (pack / "anacross_pack_info.json").write_text(json.dumps(info, indent=2) + "\n")
    rels = []
    if "w13c1" in stages:
        rels.append(G.W13C1_FILE)
    if "spectral" in stages:
        rels += list(G.SPECTRAL_FILES)
    if "anacross" in stages:
        rels += list(G.ANACROSS_FILES)
    files = G.file_table(INPUTS, rels)
    plan = {"schema": "c3_placer_gpu_pack/v2", "episodes": a.episodes, "stages": stages, "files": files,
            "source_symmetry": sym, "answer_smiles": int(sum(len(v) for v in ans.values())) if a.anacross else None,
            "spectra3": spectra3, "spectra16": spectra16, "anacross_bundles": bundles,
            "manifest_rows": int(len(man)), "need_w13c1": int(man.need_w13c1.sum()),
            "w13c1_reused_from": str(a.reuse_w13c1) if a.reuse_w13c1 else None, "coverage": coverage,
            "w13c1_reused_rows": int((~man.need_w13c1.astype(bool) & (man.parity_kind != "known_w13c1")).sum()),
            "need_spectral": int(man.need_spectral.sum()), "parity_rows": man.parity_kind.value_counts().to_dict()}
    (pack / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    uploads = []
    for p in sorted(pack.rglob("*")):
        if p.is_file() and not p.name.endswith(".recon.json") and "smoke_" not in str(p.relative_to(pack)):
            rel = p.relative_to(pack).as_posix()
            uploads.append({"local": str(p), "dest": f"pack/{rel}", "flat": flat_name(f"pack/{rel}"),
                            "bytes": p.stat().st_size, "sha256": G.sha256_file(p)})
    for f in files:
        uploads.append({"local": str(INPUTS / f["rel"]), "dest": f"inputs/{f['rel']}", "flat": flat_name(f"inputs/{f['rel']}"),
                        "bytes": f["bytes"], "sha256": f["sha256"]})
    (pack.parent / f"gpu_uploads_{a.episodes}.json").write_text(json.dumps(uploads, indent=2) + "\n")
    summ = {k: plan[k] for k in ("manifest_rows", "need_w13c1", "need_spectral", "parity_rows", "stages")}
    summ["upload_bytes"] = int(sum(u["bytes"] or 0 for u in uploads))
    log(json.dumps(summ))
    (HERE / f"gpu_pack_{a.episodes}_plan.json").write_text(json.dumps({**summ, "files": files,
                                                                         "anacross_bundles": bundles}, indent=2) + "\n")
    if a.local_smoke:
        mirror = OUT_DIR / "smoke_inputs_mirror"
        if mirror.exists():
            shutil.rmtree(mirror)
        for f in files:
            dst = mirror / f["rel"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(INPUTS / f["rel"], dst)
        mids = sorted(set(man.molecule_id))[: a.local_smoke]
        sm = man[man.molecule_id.isin(mids) | (man.parity_kind != "")].copy()
        sm = pd.concat([sm[sm.parity_kind == ""]] + [sm[sm.parity_kind == k].head(20) for k in ("known_w13c1", "reach_spectral")])
        spack = OUT_DIR / f"smoke_pack_{a.episodes}"
        if spack.exists():
            shutil.rmtree(spack)
        shutil.copytree(pack, spack, ignore=shutil.ignore_patterns("anacross_sets*"))
        sm.to_parquet(spack / "manifest.parquet", index=False)
        out = OUT_DIR / f"smoke_out_{a.episodes}"
        if out.exists():
            shutil.rmtree(out)
        with ReadGuard(HERE / f"local_smoke_{a.episodes}_read_guard.json") as g2:
            g2.dev_ids = set(q.molecule_id.astype(str))
            G.remote_main(["--pack", str(spack), "--inputs", str(mirror), "--out", str(out),
                           "--stages", ",".join(s for s in stages if s != "anacross"), "--device", "cpu"])
        st = json.loads((out / "status.json").read_text())
        (HERE / f"local_smoke_{a.episodes}_status.json").write_text(json.dumps(st, indent=2) + "\n")
        log(f"local smoke parity: {json.dumps(st['parity'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
