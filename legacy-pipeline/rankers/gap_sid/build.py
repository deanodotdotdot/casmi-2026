"""gap-sid: PubChem substance-record counts as documentation evidence (the gap round, 6 November 2026).

One run does the three things the experiment needs before the quick screen (rankers/quickscreen.py):

1. verifies the downloaded arrays of the public Kaggle dataset prvsiyan/pubchem-popularity-counts (CC0) against the
   dataset's own PROVENANCE.json (sha256) and manifest (length, dtype), and records them (sources.json);
2. the pre-fit table (step1.json, step1.md): on the tier-1 dev class-2 lists of the GLACIER-clean dev molecules, the
   dataset's coverage of the candidate keys and, for would-be A (the ordinary table) and the regrouped "kept" table,
   split by refs == "0" and the rest, how the answer stands under sid_log, pop_public and our pop alone;
3. the five column blocks (build/gap_sid/blocks/*.parquet) with their record (blocks.json).

Columns (nine, fixed in the brief). Raw, per candidate key: sid_log = ln(1 + substance records), sidpm_log =
ln(1 + the dataset's PubMed count), pop_public = sid_log + sidpm_log; NaN for a key the dataset lacks. Within the list
(one condition and molecule_id), for sid_log and pop_public: _rank (1 = highest, ties averaged), _z (population
z-score over the list's rows that have a value; 0 when they are all equal) and _gap (the row's value minus the best
other row's; NaN when no other row has a value). Rows without a value have NaN in all nine. Nothing depends on the
order of the rows, and nothing on is_answer except the resampled tables' donor rule:

  in the two "resampled" tables every retiered answer (is_answer and tier_b == 1) takes the raw counts of one donor
  row, a tier-B non-answer row of the same list drawn with rankers.regroup.donor(molecule_id, keys) (its own values
  if the list has none), and the within-list columns are computed after the substitution. The donor is drawn from the
  list's rows; the tables' own donor was drawn from the whole 5 ppm window and is not recorded.

The tier-1 blocks hold only the class1 and class2 rows of the GLACIER-clean dev molecules (the rows the quick screen
reads); final-slice molecules are filtered out by molecule id before anything else is done with a table.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec python -I rankers/gap_sid/build.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", ROOT)).resolve()
BUNDLE = INPUT / "build/lab/bundles/9f91b972317fd6c8c057909cefd29318162ea3ce146cc2b46d38642dc58c23df"
RAW = ROOT / "build/gap_sid/raw"
BLOCKS = ROOT / "build/gap_sid/blocks"
RESULTS = ROOT / "results/gap/sid"
KEY = ["condition", "molecule_id", "candidate_key"]
LIST = ["condition", "molecule_id"]
TABLES = {  # block name -> (table, tier-1 table?, resampled rule?)
    "t2_ordinary": (BUNDLE / "candidates_t2_ordinary/candidates.parquet", False, False),
    "t2_resampled": (BUNDLE / "candidates_t2_resampled/candidates.parquet", False, True),
    "t1_ordinary": (INPUT / "build/merge/rerank_t1_top300.parquet", True, False),
    "t1_kept": (INPUT / "build/merge/rerank_t1_retier_top300.parquet", True, False),
    "t1_resampled": (INPUT / "build/merge/rerank_t1_retier_resample_top300.parquet", True, True),
}
KEEP_IDS = INPUT / "build/rankers/regroup/dev_glacier_clean.txt"
DATASET = "prvsiyan/pubchem-popularity-counts"
URL = "https://www.kaggle.com/datasets/prvsiyan/pubchem-popularity-counts"
FILES = ["README.md", "PROVENANCE.json", "ap2pop_manifest.json", "build_popularity.py", "ap2pop_ik14.npy",
         "ap2pop_ik14_sid.npy", "ap2pop_ik14_pmid.npy"]
COLUMNS = ["sid_log", "sidpm_log", "pop_public", "sid_log_rank", "sid_log_z", "sid_log_gap", "pop_public_rank",
           "pop_public_z", "pop_public_gap"]
BOOT, SEED, CUT = 2000, 0, 25


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, doc) -> None:
    if path.exists():
        raise SystemExit(f"{path} exists: completed evidence is never overwritten")
    path.write_text(json.dumps(doc, indent=1) + "\n")


def ids_file(path: Path) -> set[str]:
    return {line.split("#")[0].strip() for line in path.read_text().splitlines() if line.split("#")[0].strip()}


# ------------------------------------------------------------------------------------------------------- the dataset

def sources() -> dict:
    """sha256 of the seven downloaded files against the dataset's PROVENANCE.json (the provenance file itself is not
    listed there)."""
    prov = json.loads((RAW / "PROVENANCE.json").read_text())
    out = {"dataset": DATASET, "url": URL, "licence": "CC0-1.0 (the dataset's README and PROVENANCE.json)",
           "fetched_with": "kaggle datasets download prvsiyan/pubchem-popularity-counts -f FILE (6 November 2026)",
           "pubchem_inputs": [{k: i[k] for k in ("file", "url", "server_last_modified", "sha256")} for i in prov["inputs"]],
           "files": {}}
    for name in FILES:
        digest, want = sha256(RAW / name), prov["outputs"].get(name, {}).get("sha256")
        if want is not None and digest != want:
            raise SystemExit(f"{name}: sha256 {digest} differs from PROVENANCE.json's {want}")
        out["files"][name] = {"bytes": (RAW / name).stat().st_size, "sha256": digest,
                              "matches_provenance": None if want is None else True}
    return out


class Counts:
    """The dataset's three arrays, memory-mapped: sorted unique S14 keys with their substance and PubMed counts."""

    def __init__(self):
        manifest = json.loads((RAW / "ap2pop_manifest.json").read_text())
        self.keys = np.load(RAW / "ap2pop_ik14.npy", mmap_mode="r", allow_pickle=False)
        self.sid = np.load(RAW / "ap2pop_ik14_sid.npy", mmap_mode="r", allow_pickle=False)
        self.pmid = np.load(RAW / "ap2pop_ik14_pmid.npy", mmap_mode="r", allow_pickle=False)
        n = int(manifest["n_blocks"])
        if self.keys.dtype != np.dtype("S14") or self.keys.shape != (n,):
            raise SystemExit(f"keys: {self.keys.dtype} {self.keys.shape}, expected S14 ({n},)")
        for a in (self.sid, self.pmid):
            if a.dtype != np.dtype("uint32") or a.shape != (n,):
                raise SystemExit(f"counts: {a.dtype} {a.shape}, expected uint32 ({n},)")
        sample = np.asarray(self.keys[:: max(1, n // 200_000)])
        head = np.asarray(self.keys[:1_000_000])
        if not ((sample[1:] > sample[:-1]).all() and (head[1:] > head[:-1]).all()):
            raise SystemExit("keys are not sorted ascending and unique on the checked rows")
        self.n = n

    def lookup(self, keys) -> pd.DataFrame:
        """sid_count and pmid_count (NaN where the dataset lacks the key) indexed by the unique `keys`."""
        q = np.array(sorted(set(keys)), dtype="S14")
        i = np.minimum(np.searchsorted(self.keys, q), self.n - 1)
        found = np.asarray(self.keys[i]) == q
        sid = np.where(found, np.asarray(self.sid[i], np.float64), np.nan)
        pmid = np.where(found, np.asarray(self.pmid[i], np.float64), np.nan)
        return pd.DataFrame({"sid_count": sid, "pmid_count": pmid}, index=pd.Index(q.astype(str), name="candidate_key"))


# ------------------------------------------------------------------------------------------------------- the columns

def raw_columns(df: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    got = counts.reindex(df["candidate_key"].to_numpy())
    df["sid_count"], df["pmid_count"] = got["sid_count"].to_numpy(), got["pmid_count"].to_numpy()
    return df


def resample(df: pd.DataFrame) -> dict:
    """The resampled tables' rule (module docstring), applied in place to sid_count and pmid_count."""
    from rankers.regroup import donor
    key_at = dict(zip(zip(df["condition"], df["molecule_id"], df["candidate_key"]), range(len(df))))
    retiered = df["is_answer"].to_numpy() & (df["tier_b"].to_numpy() == 1)
    pool = (~df["is_answer"].to_numpy()) & (df["tier_b"].to_numpy() == 1)
    donors = df[pool].groupby(LIST, sort=False)["candidate_key"].agg(list).to_dict()
    sid, pmid = df["sid_count"].to_numpy().copy(), df["pmid_count"].to_numpy().copy()
    new_sid, new_pmid = sid.copy(), pmid.copy()
    done = kept = 0
    for row in np.flatnonzero(retiered):
        cond, mol = df["condition"].iat[row], df["molecule_id"].iat[row]
        d = donor(mol, donors.get((cond, mol), []))
        if d is None:
            kept += 1
            continue
        src = key_at[(cond, mol, d)]
        new_sid[row], new_pmid[row] = sid[src], pmid[src]  # the donor's raw values, read before any substitution
        done += 1
    df["sid_count"], df["pmid_count"] = new_sid, new_pmid
    return {"retiered_answer_rows": int(retiered.sum()), "given_a_donor": done, "kept_own_no_donor_in_list": kept,
            "answer_rows_left_alone_tier_a": int((df["is_answer"].to_numpy() & (df["tier_b"].to_numpy() != 1)).sum())}


def within(df: pd.DataFrame, col: str) -> None:
    """col's _rank, _z and _gap within each list, from the values alone."""
    x = df[col]
    g = x.groupby([df["condition"], df["molecule_id"]], sort=False)
    df[col + "_rank"] = g.rank(ascending=False, method="average")
    mean = g.transform("mean")
    sd = np.sqrt(((x - mean) ** 2).groupby([df["condition"], df["molecule_id"]], sort=False).transform("mean"))
    df[col + "_z"] = np.where(x.isna(), np.nan, np.where(sd > 0, (x - mean) / sd.where(sd > 0), 0.0))
    top = g.transform("max")
    at_top = (x == top)
    n_top = at_top.groupby([df["condition"], df["molecule_id"]], sort=False).transform("sum")
    second = x.where(x < top).groupby([df["condition"], df["molecule_id"]], sort=False).transform("max")
    other = np.where(at_top & (n_top < 2), second, top)  # the best value among the list's other rows
    df[col + "_gap"] = x.to_numpy() - other


def features(df: pd.DataFrame) -> pd.DataFrame:
    df["sid_log"], df["sidpm_log"] = np.log1p(df["sid_count"]), np.log1p(df["pmid_count"])
    df["pop_public"] = df["sid_log"] + df["sidpm_log"]
    for col in ("sid_log", "pop_public"):
        within(df, col)
    values = df[COLUMNS].to_numpy(np.float64)
    if np.isinf(values).any():
        raise SystemExit("infinite values in the block")
    return df


def read_table(path: Path, tier1: bool, keep: set[str]) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=KEY + ["tier_b", "pop", "is_answer"])
    for c in KEY:
        df[c] = df[c].astype(str)
    if tier1:  # the rows the quick screen reads; drops the final slice before anything else
        df = df[df["molecule_id"].isin(keep) & df["condition"].isin(["class1", "class2"])]
    return df.reset_index(drop=True)


# ------------------------------------------------------------------------------------------------------------ step 1

def standing(lists: pd.DataFrame, col: str) -> pd.DataFrame:
    """Per list: whether an answer row is present, its mid-rank under `col` alone (missing values as 0, the public
    prior's convention; the best answer row if there are several), its percentile and whether it is the unique top."""
    rows = []
    for (cond, mol), g in lists.groupby(LIST, sort=False):
        v = np.nan_to_num(g[col].to_numpy(np.float64), nan=0.0)
        a = g["is_answer"].to_numpy()
        if not a.any():
            rows.append((mol, False, np.nan, np.nan, False, len(v)))
            continue
        best = v[a].max()
        others = np.delete(v, int(np.flatnonzero(a & (v == best))[0]))
        above, ties = int((others > best).sum()), int((others == best).sum())
        rank = 1 + above + 0.5 * ties
        pct = ((others < best).sum() + 0.5 * ties) / len(others) if len(others) else np.nan
        rows.append((mol, True, rank, pct, above == 0 and ties == 0, len(v)))
    return pd.DataFrame(rows, columns=["molecule_id", "present", "rank", "pct", "unique_top", "size"])


def step1(tables: dict, keep: set[str]) -> dict:
    meta = pd.read_parquet(INPUT / "build/benchmark/tier1_answers.parquet", columns=["molecule_id", "refs"])
    meta = meta[meta["molecule_id"].astype(str).isin(keep)]
    refs = dict(zip(meta["molecule_id"].astype(str), meta["refs"].astype(str)))
    wb = pd.read_parquet(INPUT / "build/merge/features_t1_AB.parquet", columns=["molecule_id", "would_be"]).drop_duplicates()
    wb = wb[wb["molecule_id"].astype(str).isin(keep)]
    would_be = dict(zip(wb["molecule_id"].astype(str), wb["would_be"].astype(str)))
    ordinary = tables["t1_ordinary"]
    c2 = ordinary[ordinary["condition"] == "class2"]
    uniq = c2.drop_duplicates("candidate_key")
    doc = {"what": "gap-sid step 1 (rankers/gap_sid/build.py): before any fit, tier-1 dev class-2 lists of the "
                   "GLACIER-clean dev molecules; every row carries its own values (no donor)",
           "conventions": {"missing": "a key the dataset lacks orders as 0 (the public prior's convention)",
                           "rank": "mid-rank under the one column alone: 1 + rows above + half the tied rows; the best "
                                   "answer row when a list has several", "mrr": f"1/rank when rank <= {CUT}, else 0; "
                                   "0 for a list without an answer row; raw table rows, no metric-key deduplication",
                           "percentile": "share of the list's other rows below the answer, ties half; lists with an answer row",
                           "top": "the answer's sid_log is strictly above every other row's; lists with an answer row",
                           "interval": f"paired bootstrap over molecules, {BOOT} resamples, seed {SEED}"},
           "coverage_class2_ordinary": {
               "lists": int(c2.groupby(LIST).ngroups), "rows": len(c2), "rows_covered": round(float(c2["sid_count"].notna().mean()), 4),
               "unique_keys": len(uniq), "unique_keys_covered": round(float(uniq["sid_count"].notna().mean()), 4),
               "tier_a_rows_covered": round(float(c2.loc[c2["tier_b"] == 0, "sid_count"].notna().mean()), 4),
               "tier_b_rows_covered": round(float(c2.loc[c2["tier_b"] == 1, "sid_count"].notna().mean()), 4),
               "answer_rows": int(c2["is_answer"].sum()), "answer_rows_covered": round(float(c2.loc[c2["is_answer"], "sid_count"].notna().mean()), 4),
               "our_pop_zero_rows": round(float((c2["pop"] == 0).mean()), 4),
               "our_pop_zero_answer_rows": round(float((c2.loc[c2["is_answer"], "pop"] == 0).mean()), 4)},
           "groups": {}}
    a_lists = c2[c2["molecule_id"].map(would_be) == "A"]
    kept = tables["t1_kept"]
    kept = kept[kept["condition"] == "class2"]
    rng_seed = SEED
    for name, lists in (("would_be_A", a_lists), ("regrouped_kept", kept)):
        st = {col: standing(lists, col).set_index("molecule_id") for col in ("sid_log", "pop_public", "pop")}
        mols = st["pop"].index.to_numpy()
        zero = np.array([refs.get(m) == "0" for m in mols])
        rr = {col: np.where(s["present"] & (s["rank"] <= CUT), 1.0 / s["rank"].where(s["present"], 1.0), 0.0) for col, s in st.items()}
        for label, mask in (("refs_0", zero), ("refs_ge_1", ~zero)):
            present = st["pop"]["present"].to_numpy() & mask
            d = (rr["pop_public"] - rr["pop"])[mask]
            rng = np.random.default_rng(rng_seed)
            boot = d[rng.integers(0, len(d), size=(BOOT, len(d)))].mean(axis=1) if len(d) else np.array([np.nan])
            doc["groups"][f"{name}_{label}"] = {
                "n": int(mask.sum()), "n_answer_in_list": int(present.sum()),
                "answer_rows_covered": round(float(lists.loc[lists["is_answer"].to_numpy() & lists["molecule_id"].isin(set(mols[mask])).to_numpy(), "sid_count"].notna().mean()), 4),
                "answer_unique_top_sid_log": round(float(st["sid_log"]["unique_top"].to_numpy()[present].mean()), 4),
                "answer_unique_top_pop": round(float(st["pop"]["unique_top"].to_numpy()[present].mean()), 4),
                "answer_percentile": {col: round(float(s["pct"].to_numpy()[present].mean()), 4) for col, s in st.items()},
                "mrr_alone": {col: round(float(rr[col][mask].mean()), 4) for col in ("sid_log", "pop_public", "pop")},
                "mrr_pop_public_minus_pop": round(float(d.mean()), 4),
                "ci95": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)]}
    return doc


def step1_md(doc: dict) -> str:
    c = doc["coverage_class2_ordinary"]
    lines = [f"Coverage (class-2 lists of the ordinary table, {c['lists']} lists): {c['rows_covered']:.1%} of {c['rows']} rows, "
             f"{c['unique_keys_covered']:.1%} of {c['unique_keys']} unique keys, {c['answer_rows_covered']:.1%} of {c['answer_rows']} answer rows "
             f"(tier-A rows {c['tier_a_rows_covered']:.1%}, tier-B rows {c['tier_b_rows_covered']:.1%}). Our `pop` is 0 for "
             f"{c['our_pop_zero_rows']:.1%} of the rows and {c['our_pop_zero_answer_rows']:.1%} of the answer rows.", "",
             "| lists | n (answer in list) | answer rows the dataset covers | answer strictly top by `sid_log` | answer's percentile: `sid_log` / `pop_public` / our `pop` | "
             "MRR alone: `pop_public` / our `pop` | difference [95 %] |", "|---|---|---|---|---|---|---|"]
    for name, g in doc["groups"].items():
        p, m = g["answer_percentile"], g["mrr_alone"]
        lines.append(f"| {name} | {g['n']} ({g['n_answer_in_list']}) | {g['answer_rows_covered']:.3f} | {g['answer_unique_top_sid_log']:.3f} | {p['sid_log']:.3f} / {p['pop_public']:.3f} / {p['pop']:.3f} | "
                     f"{m['pop_public']:.3f} / {m['pop']:.3f} | {g['mrr_pop_public_minus_pop']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}] |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------------------------- main

def main() -> None:
    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    BLOCKS.mkdir(parents=True, exist_ok=False)
    src = sources()
    write_json(RESULTS / "sources.json", src)
    log("sources verified against PROVENANCE.json")
    counts = Counts()
    keep = ids_file(KEEP_IDS)
    tables = {name: read_table(path, tier1, keep) for name, (path, tier1, _) in TABLES.items()}
    table = counts.lookup(np.concatenate([t["candidate_key"].to_numpy() for t in tables.values()]))
    log(f"{len(table)} unique candidate keys looked up, {table['sid_count'].notna().mean():.4f} covered")
    record = {"what": "gap-sid column blocks (rankers/gap_sid/build.py)", "columns": COLUMNS,
              "donor_rule": "resampled tables: each retiered answer (is_answer and tier_b == 1) takes the raw substance and "
                            "PubMed counts of rankers.regroup.donor(molecule_id, the list's tier-B non-answer keys); the "
                            "donor is drawn from the list's rows (the tables' own donor came from the whole 5 ppm window "
                            "and is not recorded); within-list columns are computed after the substitution",
              "dataset_blocks": counts.n, "unique_keys": len(table), "unique_keys_covered": round(float(table["sid_count"].notna().mean()), 4),
              "blocks": {}}
    for name, (path, tier1, resampled) in TABLES.items():
        df = raw_columns(tables[name], table)
        note = resample(df) if resampled else None
        if name in ("t1_ordinary", "t1_kept"):
            tables[name] = features(df.copy())
        df = features(df)
        out = BLOCKS / f"{name}.parquet"
        df[KEY + COLUMNS].to_parquet(out, index=False)
        record["blocks"][name] = {"table": str(path), "rows": len(df), "lists": int(df.groupby(LIST).ngroups),
                                  "rows_with_a_value": round(float(df["sid_log"].notna().mean()), 4),
                                  "resampled": note, "path": str(out), "sha256": sha256(out)}
        log(f"{name}: {len(df)} rows -> {out}" + (f"; {note}" if note else ""))
    write_json(RESULTS / "blocks.json", record)
    doc = step1(tables, keep)
    write_json(RESULTS / "step1.json", doc)
    (RESULTS / "step1.md").write_text(step1_md(doc))
    print(step1_md(doc), flush=True)
    log(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
