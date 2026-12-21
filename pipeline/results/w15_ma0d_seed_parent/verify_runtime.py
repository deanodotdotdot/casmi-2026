"""Reproduce the named-file-handle read receipt and saved-feature resume check."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    import pandas as pd
    from pipeline.evaluation import catalog, dev04_cube as DC
    from pipeline.paths import OUT
    from pipeline.results.w15_ma0d_seed_parent import strict_io as IO
    from pipeline.results.w15_ma0d_seed_parent.audit_parent_coverage import ALLOWED_DATASETS

    IO.install_read_guards()
    counts = {}
    for ds in ALLOWED_DATASETS:
        population, answers = catalog.population(ds), catalog.answers(ds)
        spectra = pd.read_parquet(DC._spectra_parquet_for(ds))
        counts[ds] = dict(population_rows=len(population), answer_rows=len(answers),
            spectra_rows=len(spectra), spectra_molecules=int(spectra.molecule_id.nunique()))
    dest = Path(__file__).resolve().parent
    result = {**IO.lock_receipt(), "counts": counts, "reads": IO.read_log()}
    (dest / "file_handle_guard_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "reads"}), flush=True)
    if not args.resume:
        return

    from pipeline.results.w15_ma0d_seed_parent.parent_feature_factory import ParentFeatureFactory
    factory = ParentFeatureFactory(threads=1)
    for path in sorted((OUT / "w15_ma0d_seed_parent/episode_cache").glob("baseline_*.jsonl")):
        with path.open() as stream:
            for line in stream:
                ep = json.loads(line)["episode"]
                pair = ep["dataset"], ep["molecule_id"]
                if pair not in IO.dev04_pairs():
                    raise PermissionError("episode contains a non-development query")
                rows = ep["novel_rows"]
                coords = tuple((str(r["key"]), str(r.get("smiles")), str(r.get("best_parent_key"))) for r in rows)
                pool_id = hashlib.sha256(json.dumps(coords, separators=(",", ":")).encode()).hexdigest()
                saved = next((v for k, v in factory.saved_pools.items() if k[:3] == (*pair, pool_id)), None)
                if not saved:
                    continue
                def refuse_simulation(*_):
                    raise RuntimeError("saved feature pool unexpectedly requested simulation")
                factory.ensure_sims = refuse_simulation
                actual = factory(rows, dataset=pair[0], molecule_id=pair[1], context=f"episodes:{ep['condition']}",
                    parent_exclusions=frozenset(ep.get("parent_exclusions", ())))
                differences = [abs(float(a.get("dd_composite", 0))-float(b.get("dd_composite", 0)))
                    for a, b in zip(actual, saved)]
                receipt = dict(dataset=pair[0], molecule_id=pair[1], rows=len(rows),
                    max_abs_dd_diff=max(differences, default=0), models_loaded=len(factory.models),
                    saved_pools_available=len(factory.saved_pools), **IO.lock_receipt())
                assert receipt["max_abs_dd_diff"] == 0 and not factory.models
                (dest / "resume_verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
                print(json.dumps(receipt), flush=True)
                return
    raise RuntimeError("no matching saved development pool was available")


if __name__ == "__main__":
    main()
