"""gap2-masked: experiment 8's cross-fit plus the non-clean dev molecules' lists with GLACIER's columns blanked.

Question. Added to experiment 8's cross-fit (rankers/gap_crossfit2/crossfit2.py: tier 2 plus the 609 GLACIER-clean
would-be A and B dev molecules, the regrouped lists held at 0.2 of the class-2 weight), do the other would-be A and B
dev molecules' lists, with GLACIER's seven columns blanked, leave the readings on the 609 at least as good?

Design (fixed in build/lab/task.md before the run; one candidate):
- the blank: what a served list holds when GLACIER has nothing to say about any candidate; the scorer
  (predict/scorers/glacier/_scorer.py score) leaves all seven columns NaN on every row then, and `prep` counts the
  training lists that already look like that;
- the added rows: every dev molecule (outside the final slice) that is would-be A or B and not GLACIER-clean: its rows
  of the bundle's tier-1 ordinary table (five conditions), and its regrouped list with resampled counts where it is
  would-be B, read with a filter on the molecule ids (no other molecule's rows are loaded), the seven glacier_*
  columns set to NaN. They are in every fold's training rows and are never read;
- the fits and the read: experiment 8's functions unchanged (the same 609 molecules, five folds, Reweighted at 0.2
  over each fold's rows, 92 columns, 720 rounds, 8 threads, each fold read against build/quickscreen/base).

How the rows get in: rankers.gap_crossfit.crossfit.fold reads four frames and puts all of t2_plain and t2_regrouped
in every fold. `prep` appends the added rows to those two frames (the tier-2-only frames are kept beside them), so
the reused code is unchanged and its records' "tier2_*" counts include the added rows (prep.json has the split).

  python -I rankers/gap2_masked/masked.py prep      # experiment 8's prep, the added rows, the blank, the checks
  python -I rankers/gap2_masked/masked.py weights   # every fold's weight and share, nothing fitted
  python -I rankers/gap2_masked/masked.py fold K    # fit and read fold K (five processes, one per fold)
  python -I rankers/gap2_masked/masked.py report    # results/gap2/masked/masked.json and screen.md

Inputs are read from MASS_SPEC_INPUT_ROOT; outputs go to build/gap2_masked and results/gap2/masked only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers import quickscreen as Q  # noqa: E402
from rankers.gap_crossfit import crossfit as C  # noqa: E402
from rankers.gap_crossfit2 import crossfit2 as X  # noqa: E402

OUT = ROOT / "build/gap2_masked"
RESULTS = ROOT / "results/gap2/masked"
FIRST = ROOT / "results/gap/crossfit"  # gap-crossfit's committed folds
EXP8 = ROOT / "results/gap/crossfit2"  # experiment 8's committed record
EXP8_BUILD = Q.INPUT.parent / "mass-spec-gap-crossfit2/build/gap_crossfit2"  # its per-molecule rows and fit records (read only)
GLACIER = ["glacier_cos", "glacier_cos_max", "glacier_cos_rank", "glacier_cos_gap", "glacier_cos_z", "glacier_n", "glacier_na_cos"]
NOISE = {"source": "results/gap/bag/README.md (the largest of four reseeds)", "group": 0.017, "refs0_subset": 0.032,
         "expected_board": 0.0013, "test_like_board": 0.003}
C.OUT = X.OUT = OUT  # the reused functions read their modules' OUT
X.FIRST_BUILD = EXP8_BUILD  # X.paired: this experiment's per-molecule rows beside experiment 8's


def rows_of(variant: str, molecules: set) -> pd.DataFrame:
    """labtools.stages.common.joined on the bundle's tier-1 table of `variant`, restricted while reading to
    `molecules` (the candidates' and the feature blocks' rows of other molecules are never loaded)."""
    import pyarrow.parquet as pq
    from labtools.artifacts import file_hash
    inputs = C.t1_inputs(variant)
    only = [("molecule_id", "in", sorted(molecules))]

    def table(path) -> pd.DataFrame:
        t = pd.read_parquet(path, filters=only)
        for c in Q.KEY:
            t[c] = t[c].astype(str)
        if t.duplicated(Q.KEY).any():
            raise SystemExit(f"{path}: duplicate candidate identities")
        return t

    df = table(inputs["candidates"])
    digest = file_hash(inputs["candidates"]).encode()
    for key, path in inputs.items():
        if not key.startswith("features_"):
            continue
        if (pq.read_metadata(path).metadata or {}).get(b"lab.candidates_sha256") != digest:
            raise SystemExit(f"{path}: the feature block belongs to other candidates")
        df = df.merge(table(path), on=Q.KEY, how="left", validate="one_to_one", indicator=True, sort=False)
        if (df["_merge"] != "both").any():
            raise SystemExit(f"{path}: candidate rows without a feature row")
        df = df.drop(columns="_merge")
    if not set(df.molecule_id) <= set(molecules):
        raise SystemExit("the filtered read returned another molecule's rows")
    return df.reset_index(drop=True)


def silent_lists(frame: pd.DataFrame) -> dict:
    """The frame's lists (condition, molecule) by what GLACIER says in them."""
    nan = frame[GLACIER].isna()
    g = pd.DataFrame({"condition": frame.condition.to_numpy(), "molecule_id": frame.molecule_id.to_numpy(),
                      "cos": nan["glacier_cos"].to_numpy(), "all7": nan.all(axis=1).to_numpy()}).groupby(["condition", "molecule_id"], sort=False)
    cos, all7 = g["cos"].all(), g["all7"].all()
    return {"lists": int(len(cos)), "molecules": int(frame.molecule_id.nunique()),
            "lists_with_glacier_cos_missing_on_every_row": int(cos.sum()),
            "of_those_with_all_seven_columns_missing_on_every_row": int((cos & all7).sum()),
            "lists_with_all_seven_columns_missing_on_every_row": int(all7.sum()),
            "molecules_with_such_a_list": int(all7[all7].index.get_level_values("molecule_id").nunique()),
            "rows_with_a_glacier_value": int((~nan.all(axis=1)).sum()), "rows": int(len(frame))}


def prep(a) -> None:
    import pyarrow.parquet as pq
    from labtools.artifacts import atomic_json
    from labtools.evaluate import ids_file
    from labtools.stages.common import ids
    from rankers import realistic as R
    t0 = time.time()
    C.prep(a)  # experiment 8's population, folds and four frames (rankers/gap_crossfit/crossfit.py)
    folds_doc = json.loads((OUT / "folds.json").read_text())
    first = json.loads((FIRST / "folds.json").read_text())
    same = {key: folds_doc[key] == first[key] for key in ("fold", "rows", "molecules", "strata_per_fold", "checks")}
    if not all(same.values()):
        raise SystemExit(f"the folds differ from gap-crossfit's committed record: {same}")
    for k in range(C.FOLDS):
        if (OUT / f"fold{k}_ids.txt").read_text().split("\n", 1)[1] != (EXP8_BUILD / f"fold{k}_ids.txt").read_text().split("\n", 1)[1]:
            raise SystemExit(f"fold {k}'s reading molecules differ from experiment 8's")
    Q.log("the folds, frames and checks equal gap-crossfit's committed folds.json; the reading ids equal experiment 8's files")
    meta, features = C.champion()
    if [c for c in features if c.startswith("glacier")] != GLACIER:
        raise SystemExit("the model's glacier columns are not the seven named here")
    cols = Q.KEY + ["position", "is_answer"] + features

    # the added population: dev (outside the final slice), would-be A or B, not GLACIER-clean
    keep = ids_file(Q.INPUT / Q.KEEP_IDS)
    wb = pd.read_parquet(Q.INPUT / "build/merge/features_t1_AB.parquet", columns=["molecule_id", "would_be"]).drop_duplicates()
    info = pd.read_parquet(Q.INPUT / "build/benchmark/tier1_answers.parquet", columns=["molecule_id", "refs", "molecule_key", "slice"])
    for t in (wb, info):
        t["molecule_id"] = t["molecule_id"].astype(str)
    m = wb.merge(info, on="molecule_id", validate="one_to_one")
    m = m[R.dev_mask(m.molecule_id.to_numpy())]
    add = m[m.would_be.isin(["A", "B"]) & ~m.molecule_id.isin(keep)].sort_values("molecule_id").reset_index(drop=True)
    read = set(folds_doc["fold"]) | set(folds_doc["would_be_3_with_references_read_by_fold_0"])
    clean = m[m.molecule_id.isin(read)]
    if len(clean) != len(read) or set(add.molecule_id) & read:
        raise SystemExit("an added molecule is among the molecules read")
    t2_frame = pd.read_parquet(OUT / "frames/t2_plain.parquet")
    t2r_frame = pd.read_parquet(OUT / "frames/t2_regrouped.parquet")
    t2_ids = set(t2_frame.molecule_id) | set(t2r_frame.molecule_id) | ids(Q.bundle_inputs()["train_ids"])
    t2 = pd.read_parquet(Q.INPUT / "build/benchmark/tier2_answers.parquet", columns=["molecule_id", "molecule_key"])
    t2_keys = set(t2.molecule_key[t2.molecule_id.astype(str).isin(set(t2_frame.molecule_id) | set(t2r_frame.molecule_id))].astype(str))
    key = add.molecule_key.astype(str)
    shares_read, shares_t2 = key.isin(set(clean.molecule_key.astype(str))).to_numpy(), key.isin(t2_keys).to_numpy()
    before = {"molecules": int(len(add)), "by_would_be": add.would_be.value_counts().to_dict(), "by_slice": add.slice.value_counts().to_dict()}
    dropped = add[shares_read | shares_t2]
    add = add[~(shares_read | shares_t2)].reset_index(drop=True)
    checks = {
        "added_molecules_among_the_molecules_read": 0,
        "added_molecules_in_the_final_slice": int((~R.dev_mask(add.molecule_id.to_numpy())).sum()),
        "added_ids_colliding_with_tier2_ids": len(set(add.molecule_id) & t2_ids),
        "sharing_molecule_key_with_a_molecule_read": int(shares_read.sum()),
        "sharing_molecule_key_with_a_tier2_training_molecule": int(shares_t2.sum()),
        "dropped_for_a_shared_molecule_key": {"n": int(len(dropped)), "by_would_be": dropped.would_be.value_counts().to_dict(),
                                              "by_slice": dropped.slice.value_counts().to_dict(), "ids": sorted(dropped.molecule_id)},
        "duplicate_molecule_keys_among_the_added (kept: all of them are training rows only)": int(add.molecule_key.duplicated().sum()),
    }
    if checks["added_molecules_in_the_final_slice"] or checks["added_ids_colliding_with_tier2_ids"]:
        raise SystemExit(f"the added population fails a check: {checks}")
    ids_in_table = set(pq.read_table(C.t1_inputs("ordinary")["candidates"], columns=["molecule_id"]).column("molecule_id").unique().to_pylist())
    checks["final_slice_molecules_in_the_bundles_tier1_table (ids only; what C.prep loads)"] = int((~R.dev_mask(np.array(sorted(map(str, ids_in_table))))).sum())
    Q.log(f"added population: {len(add)} molecules after dropping {len(dropped)} for a shared molecule_key (before: {before})")

    # the filtered reader reproduces experiment 8's frame on the 609, then reads the added molecules only
    t1_frame = pd.read_parquet(OUT / "frames/t1_plain.parquet")
    again = rows_of("ordinary", set(folds_doc["fold"]))[cols]
    pd.testing.assert_frame_equal(again, t1_frame, check_dtype=False, check_exact=True)
    checks["filtered_reader_equals_experiment_8s_tier1_frame_on_the_609"] = True
    del again
    plain = rows_of("ordinary", set(add.molecule_id))[cols]
    b_ids = set(add.molecule_id[add.would_be == "B"])
    regrouped = rows_of("resampled", b_ids)[cols] if b_ids else plain.iloc[:0]
    for name, f in (("added plain", plain), ("added regrouped", regrouped)):
        if not pd.api.types.is_bool_dtype(f.is_answer) or f.is_answer.isna().any() or (f.position > meta["top"]).any():
            raise SystemExit(f"{name}: labels or positions outside the model's scope")
        if np.isinf(f[features].to_numpy(np.float64)).any():
            raise SystemExit(f"{name}: infinite feature values")
    if set(plain.molecule_id) != set(add.molecule_id) or (len(regrouped) and set(regrouped.condition) != {"class2"}):
        raise SystemExit("the added frames miss a molecule, or the regrouped lists are not class2 only")

    # the blank: all seven columns NaN on every row, the pattern of a list GLACIER says nothing about
    pattern = {"pattern": "all seven glacier_* columns NaN on every row of the list",
               "why": "predict/scorers/glacier/_scorer.py score: X starts as NaN and is filled only for simulated candidates; a list "
                      "with no measured spectrum GLACIER models, or no multi-member formula group among S4's first 40, stays NaN",
               "training_lists_before_adding": {"tier2_plain": silent_lists(t2_frame), "tier2_regrouped": silent_lists(t2r_frame),
                                                "tier1_plain_609": silent_lists(t1_frame),
                                                "tier1_regrouped_609": silent_lists(pd.read_parquet(OUT / "frames/t1_regrouped.parquet"))},
               "added_before_blanking": {"plain": silent_lists(plain), "regrouped": silent_lists(regrouped) if len(regrouped) else None}}
    for f in (plain, regrouped):
        f[GLACIER] = np.nan
    pattern["added_after_blanking"] = {"plain": silent_lists(plain), "regrouped": silent_lists(regrouped) if len(regrouped) else None}
    slice_of, wb_of = dict(zip(add.molecule_id, add.slice)), dict(zip(add.molecule_id, add.would_be))

    def by(f: pd.DataFrame, of: dict) -> dict:
        s = f.molecule_id.map(of)
        return {str(v): {"rows": int((s == v).sum()), "molecules": int(f.molecule_id[s == v].nunique()),
                         "lists": int(f[s == v].drop_duplicates(["condition", "molecule_id"]).shape[0])} for v in sorted(set(of.values()))}

    added = {"molecules": int(len(add)), "by_would_be": add.would_be.value_counts().to_dict(), "by_slice": add.slice.value_counts().to_dict(),
             "refs": add.refs.astype(str).value_counts().to_dict(), "before_dropping": before,
             "plain": {"rows": int(len(plain)), "molecules": int(plain.molecule_id.nunique()), "conditions": plain.condition.value_counts().to_dict(),
                       "by_slice": by(plain, slice_of), "by_would_be": by(plain, wb_of)},
             "regrouped": {"rows": int(len(regrouped)), "molecules": int(regrouped.molecule_id.nunique()), "by_slice": by(regrouped, slice_of)},
             "ids": sorted(add.molecule_id)}
    # the added rows ride in the two frames C.fold puts in every fold; the tier-2-only frames are kept beside them
    for name, extra, frame in (("t2_plain", plain, t2_frame), ("t2_regrouped", regrouped, t2r_frame)):
        (OUT / "frames" / f"{name}.parquet").rename(OUT / "frames" / f"{name}_tier2_only.parquet")
        pd.concat([frame, extra[list(frame.columns)]], ignore_index=True).to_parquet(OUT / "frames" / f"{name}.parquet", index=False)
    doc = {"what": "gap2-masked prep (rankers/gap2_masked/masked.py prep)", "added": added, "blank": pattern, "checks": checks,
           "frames": {"t2_plain": {"tier2_rows": int(len(t2_frame)), "added_rows": int(len(plain))},
                      "t2_regrouped": {"tier2_rows": int(len(t2r_frame)), "added_rows": int(len(regrouped))}},
           "folds_equal_gap_crossfit": same, "seconds": round(time.time() - t0, 1)}
    atomic_json(OUT / "prep.json", doc)
    print(json.dumps({k: v for k, v in doc.items()} | {"added": {k: v for k, v in added.items() if k != "ids"}}, indent=1), flush=True)


def fold(a) -> None:
    import xgboost as xgb
    from labtools.artifacts import atomic_json
    prep_doc = json.loads((OUT / "prep.json").read_text())
    read_ids = set((OUT / f"fold{a.k}_ids.txt").read_text().split("\n", 1)[1].split())
    if read_ids & set(prep_doc["added"]["ids"]):
        raise SystemExit("an added molecule is read by this fold")
    train = xgb.train

    def recording(*args, **kw):  # the booster's full gain table (C.fold records the 25 largest shares only)
        booster = train(*args, **kw)
        atomic_json(OUT / f"fold{a.k}/gain.json", booster.get_score(importance_type="total_gain"))
        return booster

    xgb.train = recording
    X.fold(a)  # experiment 8's fold: C.fold with the Reweighted weighting, the weight check, weight.json


def glacier_split_share(model: dict) -> float:
    """The share of a model's splits that test one of GLACIER's seven columns."""
    idx = {i for i, c in enumerate(model["features"]) if c in GLACIER}
    n = hit = 0
    for t in model["trees"]:
        for f, left in zip(t["feature"], t["left"]):
            if left >= 0:
                n += 1
                hit += f in idx
    return round(hit / n, 5)


def report(a) -> None:
    from labtools.artifacts import atomic_json, file_hash
    from rankers import realistic as R
    RESULTS.mkdir(parents=True, exist_ok=True)
    if (RESULTS / "masked.json").exists():
        raise SystemExit("results/gap2/masked/masked.json exists: completed evidence is not overwritten")
    C.RESULTS = OUT / f"report_{int(time.time())}"  # gap-crossfit's report, written to the build directory and relabelled below
    C.report(a)
    doc = json.loads((C.RESULTS / "crossfit.json").read_text())
    exp8 = json.loads((EXP8 / "crossfit2.json").read_text())
    prep_doc = json.loads((OUT / "prep.json").read_text())
    doc["what"] = ("gap2-masked: experiment 8's cross-fit (gap-crossfit2) with the non-clean would-be A and B dev molecules' lists added to "
                   "every fold's training rows, GLACIER's seven columns blanked, minus the quick screen's base "
                   "(rankers/gap2_masked/masked.py report; the readings by rankers/gap_crossfit/crossfit.py report)")
    doc["note_fits"] = "the fit records' tier2_* rows and molecules include the added ones (prep.frames has the split)"
    doc["added"] = {k: v for k, v in prep_doc["added"].items() if k != "ids"}
    doc["blank"], doc["checks"], doc["frames"] = prep_doc["blank"], prep_doc["checks"], prep_doc["frames"]
    doc["weights"] = {str(k): json.loads((OUT / f"fold{k}/weight.json").read_text()) for k in range(C.FOLDS)}
    doc["weights_check_before_fitting_equals_the_fits"] = json.loads((OUT / "weights_check.json").read_text()) == doc["weights"]
    doc["read_molecules_in_training_rows"] = {k: f["read_molecules_in_training_rows"] for k, f in doc["fits"].items()}
    doc["noise_floor"] = NOISE
    killed = OUT / "fold3_killed_first_run/gain.json"  # the first run of folds 3 and 4 was killed; fold 3 had written its gain table
    doc["rerun"] = {"what": "the five folds were started side by side; the processes of folds 3 and 4 disappeared without a traceback (fold 3 after "
                            "its fit, fold 4 during it; the machine had 43 GB available and full swap afterwards, so most likely the kernel's "
                            "memory killer) and were run again, the two side by side, with the same command",
                    "fold3_gain_table_of_the_killed_run_equals_the_reruns": (json.loads(killed.read_text()) == json.loads((OUT / "fold3/gain.json").read_text()))
                    if killed.exists() else None}
    doc["exp8"] = {"record": "results/gap/crossfit2/crossfit2.json", "sha256": file_hash(EXP8 / "crossfit2.json"),
                   "groups": exp8["groups"], "test_like": exp8["test_like"], "expected_board": exp8["expected_board"],
                   "per_fold_delta": exp8["per_fold_delta"], "weights": exp8["weights"]}

    # GLACIER's share of the trees: total gain (this experiment: the full table; experiment 8 and base: the 25 largest shares
    # recorded, so a column outside them is counted as zero and bounded by the 25th share) and the share of splits (complete)
    def recorded(fit: dict) -> dict:
        g = fit["gain_share"]
        return {"seven_columns_share": round(sum(g.get(c, 0.0) for c in GLACIER), 5), "columns_recorded": [c for c in GLACIER if c in g],
                "each_unrecorded_column_is_below": min(g.values()), "by_column": {c: g.get(c) for c in GLACIER}}

    mine_gain, mine_split, exp8_gain, exp8_split = [], [], [], []
    by_column = {c: [] for c in GLACIER}
    for k in range(C.FOLDS):
        g = json.loads((OUT / f"fold{k}/gain.json").read_text())
        total = sum(g.values())
        mine_gain.append(sum(g.get(c, 0.0) for c in GLACIER) / total)
        for c in GLACIER:
            by_column[c].append(g.get(c, 0.0) / total)
        mine_split.append(glacier_split_share(json.loads((OUT / f"fold{k}/model.json").read_text())))
        exp8_gain.append(recorded(json.loads((EXP8_BUILD / f"fold{k}/fit.json").read_text())))
        exp8_split.append(glacier_split_share(json.loads((EXP8_BUILD / f"fold{k}/model.json").read_text())))
    mine_recorded = [recorded(doc["fits"][str(k)]) for k in range(C.FOLDS)]
    doc["glacier_share"] = {
        "total_gain": {
            "masked_folds_full_table": {"mean": round(float(np.mean(mine_gain)), 5), "folds": [round(v, 5) for v in mine_gain],
                                        "by_column_mean": {c: round(float(np.mean(v)), 5) for c, v in by_column.items()}},
            "masked_folds_recorded_top25": {"mean": round(float(np.mean([r["seven_columns_share"] for r in mine_recorded])), 5), "folds": mine_recorded},
            "exp8_folds_recorded_top25": {"mean": round(float(np.mean([r["seven_columns_share"] for r in exp8_gain])), 5), "folds": exp8_gain},
            "base_recorded_top25": recorded(json.loads((Q.BASE / "fit.json").read_text()))},
        "splits": {"masked_folds": {"mean": round(float(np.mean(mine_split)), 5), "folds": mine_split},
                   "exp8_folds": {"mean": round(float(np.mean(exp8_split)), 5), "folds": exp8_split},
                   "base": glacier_split_share(json.loads((Q.BASE / "model.json").read_text()))},
        "source": "this experiment: build/gap2_masked/fold*/gain.json and model.json; experiment 8: its worktree's build fold*/fit.json and model.json (read only)"}

    # this experiment minus experiment 8 on the same molecules (the same folds, the same base arm): paired differences
    refs = pd.read_parquet(Q.INPUT / "build/benchmark/tier1_answers.parquet", columns=["molecule_id", "refs"])
    refs = dict(zip(refs.molecule_id.astype(str), refs.refs.astype(str)))
    name_of = {"class1_refs": R.CLASS1, "class2_A": R.CLASS2A, "regrouped_kept": R.REGROUPED, "regrouped_resampled": R.REGROUPED_RESAMPLED}
    fold_of = json.loads((OUT / "folds.json").read_text())["fold"]
    pairs, parts, zero_d = {"groups": {}, "test_like": {}}, {}, {}

    def row(d: np.ndarray) -> dict:
        return {"n": int(len(d)), "delta": round(float(d.mean()), 4), "ci95": Q.boot_mean([(d, 1.0)]), "better": int((d > 0).sum()), "worse": int((d < 0).sum())}

    base_diff = 0.0
    for g in Q.GROUPS:
        mine, theirs = X.paired(g, fold_of)
        if len(mine) != len(theirs) or not (mine.molecule_id == theirs.molecule_id).all():
            raise SystemExit(f"{g}: the two cross-fits read other molecules")
        base_diff = max(base_diff, float((mine.baseline_rr - theirs.baseline_rr).abs().max()))
        d = (mine.candidate_rr - theirs.candidate_rr).to_numpy(np.float64)
        pairs["groups"][g] = row(d)
        if g in name_of:
            parts[name_of[g]] = (mine.molecule_id.to_numpy(), d)
        if g != "class1_refs":
            zero = np.array([refs.get(m) == "0" for m in mine.molecule_id])
            zero_d[g] = d[zero]
            pairs["test_like"][g + "_refs0"] = row(d[zero])
        else:
            zero_d[g] = d
    regrouped0 = (zero_d["regrouped_kept"] + zero_d["regrouped_resampled"]) / 2.0
    pairs["expected_board_mean"] = R.board_reading(parts, regrouped="mean")
    pairs["test_like"]["board"] = {
        "delta": round(Q.P1 * float(zero_d["class1_refs"].mean()) + Q.P2A * float(zero_d["class2_A"].mean()) + Q.P2B * float(regrouped0.mean()), 4),
        "ci95": Q.boot_mean([(zero_d["class1_refs"], Q.P1), (zero_d["class2_A"], Q.P2A), (regrouped0, Q.P2B)])}
    pairs["base_arm_largest_rr_difference_between_the_two_experiments"] = base_diff
    pairs["source"] = {"what": "experiment 8's per-molecule rows (its worktree's build, not committed), read only",
                       "files": {str(k): file_hash(EXP8_BUILD / f"fold{k}/evaluation/result.json") for k in range(C.FOLDS)}}
    doc["masked_minus_exp8"] = pairs
    atomic_json(RESULTS / "masked.json", doc)

    def cell(v: dict) -> str:
        return f"{v['delta']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]"

    lines = ["| group | n | base | masked | masked minus base [95 %] | better / worse | experiment 8 minus base | masked minus experiment 8 (paired) | better / worse | seed noise |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, g in list(doc["groups"].items()) + [(k, v) for k, v in doc["test_like"].items() if k != "board"]:
        zero = name.endswith("_refs0")
        e, p = (exp8["test_like"] if zero else exp8["groups"])[name], (pairs["test_like"] if zero else pairs["groups"])[name]
        lines.append(f"| {name} | {g['n']} | {g['base_mrr']:.4f} | {g['candidate_mrr']:.4f} | {cell(g)} | {g['better']} / {g['worse']} | {cell(e)} "
                     f"| {cell(p)} | {p['better']} / {p['worse']} | {NOISE['refs0_subset' if zero else 'group']} |")
    lines += ["", "| reading | masked minus base | experiment 8 minus base | masked minus experiment 8 (paired) | seed noise |", "|---|---|---|---|---|"]
    for p in doc["expected_board"]["mean"]:
        lines.append(f"| expected board delta, p2B {p} (regrouped term: mean of the two tables) | {cell(doc['expected_board']['mean'][p])} "
                     f"| {cell(exp8['expected_board']['mean'][p])} | {cell(pairs['expected_board_mean'][p])} | {NOISE['expected_board']} |")
    lines.append(f"| test-like board delta ({doc['test_like']['board']['definition']}) | {cell(doc['test_like']['board'])} "
                 f"| {cell(exp8['test_like']['board'])} | {cell(pairs['test_like']['board'])} | {NOISE['test_like_board']} |")
    lines += ["", "Per fold: the regrouped lists' query weight and share, and each group's delta against base (experiment 8's in brackets):", "",
              "| fold | plain class-2 lists | regrouped lists | weight | share | " + " | ".join(Q.GROUPS) + " |", "|---|---|---|---|---|" + "---|" * len(Q.GROUPS)]
    for k in range(C.FOLDS):
        w, pf, ef = doc["weights"][str(k)], doc["per_fold_delta"][str(k)], exp8["per_fold_delta"][str(k)]
        lines.append(f"| {k} | {w['plain_class2_lists']} | {w['regrouped_lists']} | {w['regrouped_query_weight']:.4f} | {w['regrouped_share_of_class2_weight']:.4f} | "
                     + " | ".join(f"{pf[g]['delta']:+.4f} ({ef[g]['delta']:+.4f}; n {pf[g]['n']})" for g in Q.GROUPS) + " |")
    gs = doc["glacier_share"]
    lines += ["", "GLACIER's seven columns in the trees (fold means):", "", "| measure | base (tier 2) | experiment 8 | masked |", "|---|---|---|---|",
              f"| share of total gain, the columns among each fit's 25 largest | {gs['total_gain']['base_recorded_top25']['seven_columns_share']:.4f} "
              f"| {gs['total_gain']['exp8_folds_recorded_top25']['mean']:.4f} | {gs['total_gain']['masked_folds_recorded_top25']['mean']:.4f} |",
              f"| share of total gain, all seven (full table) | | | {gs['total_gain']['masked_folds_full_table']['mean']:.4f} |",
              f"| share of splits, all seven | {gs['splits']['base']:.4f} | {gs['splits']['exp8_folds']['mean']:.4f} | {gs['splits']['masked_folds']['mean']:.4f} |"]
    (RESULTS / "screen.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("prep")
    sub.add_parser("weights")
    f = sub.add_parser("fold")
    f.add_argument("k", type=int, choices=range(C.FOLDS))
    sub.add_parser("report")
    a = ap.parse_args()
    {"prep": prep, "weights": X.weights, "fold": fold, "report": report}[a.command](a)


if __name__ == "__main__":
    main()
