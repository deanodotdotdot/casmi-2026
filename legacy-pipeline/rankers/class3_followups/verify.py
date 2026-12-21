"""Record parity with the original screen and before/after serving checks."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from predict.paths import file_hash, input_path
from rankers.class3_followups.run import BUILD, RESULTS, write_json


def main():
    from rdkit import Chem
    from benchmark.scorer import key_and_composition
    out = RESULTS / "validation.json"
    if out.exists():
        raise FileExistsError(out)
    keys = ["molecule_id", "condition", "arm"]
    old = pd.read_csv(ROOT / "results/c3_round10/per_molecule.csv")
    old = old[old.arm.isin(["baseline", "mass_feasible", "conjugate_exchange", "conjugate_core"])]
    new = pd.read_csv(RESULTS / "generation.csv")
    joined = old.merge(new, on=keys, validate="one_to_one")
    assert len(joined) == len(old)
    counts = int((joined.capped_candidates != joined.n_candidates).sum())
    reach = int((joined.capped_reached != joined.reached).sum())
    assert counts == reach == 0
    oldp = pd.read_parquet(ROOT / "build/c3_round10/channel_probabilities.parquet")
    newp = pd.read_parquet(BUILD / "probabilities.parquet")
    p = oldp.merge(newp, on=keys + ["smiles"], validate="one_to_one", suffixes=("_old", "_new"))
    assert len(p) == len(oldp)
    max_delta = float(np.max(np.abs(p.p_old - p.p_new)))
    assert max_delta == 0.
    oldr = pd.read_csv(ROOT / "results/c3_round10/ranking_per_molecule.csv")
    newr = pd.read_csv(RESULTS / "class3_per_molecule.csv")
    rr = oldr.merge(newr, on=keys, validate="one_to_one", suffixes=("_old", "_new"))
    assert len(rr) == len(oldr) and np.array_equal(rr.rr_old, rr.rr_new)
    subset = BUILD / "subset"
    paths = {name: subset / name / "submission.csv" for name in ("base_before", "base_after", "mass_feasible")}
    paths["mass_feasible"] = subset / "mass_feasible_retry/submission.csv"
    assert paths["base_before"].read_bytes() == paths["base_after"].read_bytes()
    baseline_ids = None
    runs = {}
    for name, path in paths.items():
        table = pd.read_csv(path)
        assert len(table) == 40 and not table.molecule_id.duplicated().any()
        if baseline_ids is None:
            baseline_ids = table.molecule_id.tolist()
        assert table.molecule_id.tolist() == baseline_ids
        lengths = []
        for row in table.itertuples(index=False):
            smiles = row.smiles.split(";")
            assert 1 <= len(smiles) <= 25
            assert all(Chem.MolFromSmiles(s) is not None for s in smiles)
            metric = [key_and_composition(s) for s in smiles]
            assert all(k[0] is not None for k in metric)
            assert len(set(metric)) == len(metric)
            lengths.append(len(smiles))
        runs[name] = {"sha256": file_hash(path), "n": len(table), "min_length": min(lengths), "max_length": max(lengths),
                      "valid_smiles": True, "unique_metric_keys": True}
    full = (BUILD / "logs/tests_full.log").read_text()
    summary = [line for line in full.splitlines() if "passed" in line and "skipped" in line][-1]
    assert "failed" not in summary and "2 errors" in summary
    sources = ["predict/class3/channel.py", "predict/class3/generate.py", "predict/scorers/analogue.py", "predict/merge_params.json",
               "rankers/class3_followups/run.py", "rankers/class3_followups/register.py", "rankers/class3_followups/verify.py"]
    inputs = ["build/ranker/checkpoints/final/best.pt", "build/merge/query_embeddings_t1.npy", "build/ranker/pool_A.parquet"]
    write_json(out, {"original_screen": {"generator_rows": len(joined), "count_disagreements": counts, "reach_disagreements": reach,
                      "probability_rows": len(p), "max_absolute_probability_difference": max_delta, "rr_rows": len(rr), "rr_disagreements": 0},
                    "subset": {"base_before_revision": "1053220", "base_byte_identical": True, "runs": runs,
                               "torch_threads": 4, "processes": 32, "glacier_workers": "8x4", "independent_empty_sim_caches": True,
                               "failed_attempt": {"exit_code": 137, "stage": "tier-B fingerprint preprocessing", "cause": "system kill; kernel log unavailable",
                                                  "log_sha256": file_hash(BUILD / "logs/mass_subset.log"), "retry": "unchanged settings, separate output/cache after base check completed"}},
                    "tests": {"targeted": "77 passed, 1 skipped", "full_available": summary,
                              "initial_failure": "1 registration-ordering test failed; insertion beside the base variant fixed it; affected checks then passed 4/4",
                              "initial_log_sha256": file_hash(BUILD / "logs/tests_full_first.log"),
                              "command": "MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -m pytest -q tests --continue-on-collection-errors",
                              "collection_errors": ["tests/test_casmi2022.py: missing raw MoNA archive", "tests/test_readers_convert.py: missing raw MoNA archive"]},
                    "source_sha256": {p: file_hash(ROOT / p) for p in sources},
                    "input_sha256": {p: file_hash(input_path(p)) for p in inputs}, "champion_changed": False, "kaggle_submitted": False})
    print(json.dumps(json.loads(out.read_text()), indent=2))


if __name__ == "__main__":
    main()
