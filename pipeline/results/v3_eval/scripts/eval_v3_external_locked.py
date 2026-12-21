"""STRICTLY LOCKED ONE-SHOT EXTERNAL CASMI EVALUATION HARNESS FOR TRACK v3.

ZERO-LEAKAGE & LOCK INVARIANTS (MANDATORY):
  - Refuses to execute ANY subcommand (including `--prepare-external-bundle`) unless BOTH
    `--external` AND `--dev-locked <dev_locked_v3.json>` are passed AND `dev_locked_v3.json`
    passes full cryptographic SHA-256 verification (`strict_dev_folds_0_4_only=True`,
    `casmi_read=False`, 1..3 arrangements, all checkpoint & combiner JSON SHA-256s verified on disk!).
  - ZERO tuning, ZERO weight sweeping, ZERO threshold changes on CASMI 2022 transfer or CASMI 2017.
  - Evaluates ALL locked arrangements (up to 3) in ONE pass on `casmi2022_transfer` (468 mols)
    and `casmi2017` (164 mols):
      1. FIRST reproduces Wave D Primary (`0.476`) against `pipeline/results/combiner_v2/combiner_v2_external.json`,
         asserting `abs(got - want) <= 0.0002` on EVERY key slice (`all`, `unseen_all`, `key172`, `pubchem_201`)
         across `nolib`, `noref`, and `twins`!
      2. Evaluates `(a) cached_wave_d_shortlist` (clean paired apples-to-apples spectral reranking delta
         on the exact Wave D `t2_cross` shortlist).
      3. Evaluates `(b) live_end_to_end_shortlist` on full `candidates.parquet` using EACH arrangement's
         actual Ranker + S4 `npflag`/`npobt` pre-shortlist + Fix 1 `formula_llr` + recomputed live
         fragments & analogues + v3 reranking (measuring BOTH live shortlist K=100 recall AND live MRR@25!).
  - Supports fast Colab L4 bundle prep (`--prepare-external-bundle --bundle-stage ranker|shortlist|cached`)
    and consuming returned Colab score parquets (`--external-scores-dir`, repeatable).
  - Reports 10,000-rep paired bootstrap 95% CIs vs Wave D Primary (`0.476`) across all standard slices,
    prominently including the forecast row `"never seen, no reference spectrum left, annotated answer"`
    (`key172`, n=172), `PubChem-only` (`pubchem_201`, n=201), `unseen_noref_373` (n=373), `unseen_all`,
    `non_mh`, `unseen_non_mh`, `na_k`, polarity slices, and `CASMI 2017`!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import norm_adduct  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.flare.scorer import score_shortlist_multi  # noqa: E402
from pipeline.iceberg import scorer as ice_scorer  # noqa: E402
from pipeline.isomer_rank import (  # noqa: E402
    annotation_kind,
    combiner,
    cosine_cache,
    score,
    scorers,
    shortlist,
    spectral_combiner_v2 as scv2,
    stage,
    structure_prior,
)
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.featurise import (  # noqa: E402
    INSTRUMENT_OVERRIDE_SLUGS,
    SLUG_TO_INSTRUMENT_OVERRIDE,
    VALID_INSTRUMENT_OVERRIDES,
    validate_instrument_override,
)
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.combiner_v2.scripts import fit_eval_combiner_v2 as CV2  # noqa: E402
from pipeline.results.flare.scripts import eval_flare_external as EFE  # noqa: E402
from pipeline.results.forensic_0cu.scripts import eval_s4_external_locked as S4E  # noqa: E402
from pipeline.results.v3_eval.scripts import fit_eval_v3_dev as DEV3  # noqa: E402
from pipeline.results.v3_eval.scripts import infer_v3_bundle as IV3  # noqa: E402

EXTERNAL_DATASETS: tuple[str, ...] = ("casmi2022_transfer", "casmi2017")
WAVE_D_DEV_LOCKED = ROOT / "pipeline" / "results" / "combiner_v2" / "dev_locked.json"
WAVE_D_EXT_REF = ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2_external.json"
E180_KEYS_PATH = DEV3.E180_KEYS_PATH
EVAL_RUNS = INPUTS / "evaluation_runs"
OBTAINABLE_PATH = INPUTS / "isomer_rank" / "coconut_obtainable.parquet"
REFERENCE_DIR = INPUTS / "isomer_rank" / "reference"
EXT_SLICE_META_DIR = S4E.EXT_SLICE_META_DIR
COSINE_DIRS = S4E.COSINE_DIRS
NA_K_ADDUCTS = frozenset({"[M+Na]+", "[M+K]+"})

CUT = 25
BOOT = 10000
WAVE_D_PARITY_TOL = 0.0002

LEGACY_RANKER_TAGS: dict[str, str] = {
    "A_ema": "v2v2_A",
    "B_ema": "v2v2_B",
    "sim67": "sim67",
    "final30B": "final30B",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------
# Hard External Gate (MUST succeed before ANY CASMI file is ever opened!)
# ---------------------------------------------------------------------------------------------------

def enforce_locked_external_gate(external_flag: bool, dev_locked_path: str | Path | None) -> dict[str, Any]:
    """Refuse to open any external CASMI dataset without BOTH `--external` AND verified `dev_locked_v3.json`."""
    if not external_flag:
        raise RuntimeError(
            "STRICT CASMI LOCK: --external is REQUIRED to access CASMI 2022 transfer or CASMI 2017!"
        )
    if dev_locked_path is None or not str(dev_locked_path).strip():
        raise RuntimeError(
            "STRICT CASMI LOCK: --dev-locked <dev_locked_v3.json> is REQUIRED with --external!"
        )
    return IV3.verify_dev_locked_v3(Path(dev_locked_path), verify_files_on_disk=True)


# ---------------------------------------------------------------------------------------------------
# External Score Store Loader (maps `(dataset, orig_row)` with exact `(molecule_id, key)` verification)
# ---------------------------------------------------------------------------------------------------

class ExternalScoreStore:
    """Loads 1+ external score directories (`ranker_v3_scores.parquet`, `flare_v3_scores.parquet`, `glacier_v3_scores.parquet`).

    Supports merging incremental runs with either identical `orig_row` sets (e.g. Run 1 FLARE A +
    Run 2 FLARE B) OR overlapping/disjoint `orig_row` sets (e.g. cached shortlist + live shortlist),
    verifying exact `(orig_row -> key)` identity and `< 1e-12` agreement on any overlapping cells.
    """

    _META_COLS = frozenset({
        "dataset", "molecule_id", "key", "orig_row", "simulable",
        "n_pos_spec_raw", "n_neg_spec_raw", "has_na_k_spec", "has_non_mh_spec", "polarity",
    })
    _SLUG_PAT = "|".join(re.escape(s) for s in INSTRUMENT_OVERRIDE_SLUGS.values())
    _FLARE_COL_RE = re.compile(
        rf"^flare_(.+?)_((?:(?:unkinst|inst_(?:{_SLUG_PAT}))_)?(?:score|maxsim|p2a|a2p|global)_(?:fe|ma|legacy))$"
    )
    _FLARE_SUF_RE = re.compile(
        rf"^(?:(?:unkinst|inst_(?:{_SLUG_PAT}))_)?(?:score|maxsim|p2a|a2p|global)_(?:fe|ma|legacy)$"
    )
    _RANKER_COL_RE = re.compile(
        rf"^cos_(.+?)_((?:inst_(?:{_SLUG_PAT})_)?(?:fe|ma|legacy))$"
    )
    _RANKER_SUF_RE = re.compile(
        rf"^(?:inst_(?:{_SLUG_PAT})_)?(?:fe|ma|legacy)$"
    )

    @classmethod
    def _extract_inst_from_suffix(cls, suffix: str | None, default_inst: str | None) -> str | None:
        if suffix is None:
            return default_inst
        if suffix.startswith("unkinst_"):
            return "unknown"
        if suffix.startswith("inst_"):
            rest = suffix[len("inst_"):]
            slug, sep, _ = rest.partition("_")
            if sep and slug in SLUG_TO_INSTRUMENT_OVERRIDE:
                return SLUG_TO_INSTRUMENT_OVERRIDE[slug]
        return default_inst

    @classmethod
    def _parse_flare_col_meta(
        cls,
        col_s: str,
        fl_out_sum: dict[str, Any],
        default_ss: bool,
        default_inst: str | None,
    ) -> dict[str, Any]:
        """Extract exact `(strip_stereo, instrument_override)` for one FLARE parquet column.

        Consults explicit `column_metadata` first if recorded; otherwise anchors `unkinst_` / `inst_{slug}_`
        strictly to the suffix immediately following `flare_{tag}_` so tags containing `_unkinst_` or `_inst_`
        are never misclassified.
        """
        col_meta_map = fl_out_sum.get("column_metadata") or {}
        if col_s in col_meta_map and isinstance(col_meta_map[col_s], dict):
            cm_e = col_meta_map[col_s]
            return {
                "strip_stereo": bool(cm_e.get("strip_stereo", default_ss)),
                "instrument_override": cm_e.get("instrument_override", default_inst),
            }
        fl_ckpts = fl_out_sum.get("checkpoints") or {}
        eff_map = fl_out_sum.get("effective_strip_stereo_by_tag") or {}
        known_tags = sorted(set(fl_ckpts) | set(eff_map), key=len, reverse=True)
        matched_tag: str | None = None
        matched_suf: str | None = None
        for t_k in known_tags:
            pref = f"flare_{t_k}_"
            if col_s.startswith(pref):
                rem = col_s[len(pref):]
                if cls._FLARE_SUF_RE.match(rem):
                    matched_tag = t_k
                    matched_suf = rem
                    break
        if matched_tag is None:
            m = cls._FLARE_COL_RE.match(col_s)
            if m:
                matched_tag = m.group(1)
                matched_suf = m.group(2)

        col_ss = bool(default_ss)
        if matched_tag is not None:
            ck_m = fl_ckpts.get(matched_tag)
            if isinstance(ck_m, dict) and "strip_stereo" in ck_m:
                col_ss = bool(ck_m["strip_stereo"])
            elif matched_tag in eff_map:
                col_ss = bool(eff_map[matched_tag])
        col_inst = cls._extract_inst_from_suffix(matched_suf, default_inst)
        return {"strip_stereo": col_ss, "instrument_override": col_inst}

    @classmethod
    def _parse_ranker_col_meta(
        cls,
        col_s: str,
        rk_out_sum: dict[str, Any],
        default_inst: str | None,
    ) -> dict[str, Any]:
        """Extract exact `instrument_override` for one Ranker parquet column (`cos_{tag}_{inst_slug_}{preset}`)."""
        col_meta_map = rk_out_sum.get("column_metadata") or {}
        if col_s in col_meta_map and isinstance(col_meta_map[col_s], dict):
            return {"instrument_override": col_meta_map[col_s].get("instrument_override", default_inst)}
        rk_ckpts = rk_out_sum.get("checkpoints") or {}
        known_tags = sorted(rk_ckpts, key=len, reverse=True)
        matched_suf: str | None = None
        for t_k in known_tags:
            pref = f"cos_{t_k}_"
            if col_s.startswith(pref):
                rem = col_s[len(pref):]
                if cls._RANKER_SUF_RE.match(rem):
                    matched_suf = rem
                    break
        if matched_suf is None:
            m = cls._RANKER_COL_RE.match(col_s)
            if m:
                matched_suf = m.group(2)
        return {"instrument_override": cls._extract_inst_from_suffix(matched_suf, default_inst)}

    def __init__(self, score_dirs: list[Path]):
        # key_maps[(kind, ds)] -> {orig_row: key}
        self.key_maps: dict[tuple[str, str], dict[int, str]] = {}
        # col_maps[(kind, ds, col)] -> {orig_row: scalar_value}
        self.col_maps: dict[tuple[str, str, str], dict[int, Any]] = {}
        # flare_col_meta[(ds, col)] -> {"strip_stereo": bool, "instrument_override": str | None}
        self.flare_col_meta: dict[tuple[str, str], dict[str, Any]] = {}
        # ranker_col_meta[(ds, col)] -> {"instrument_override": str | None}
        self.ranker_col_meta: dict[tuple[str, str], dict[str, Any]] = {}
        for sdir in score_dirs:
            sdir = Path(sdir)
            if not sdir.is_dir():
                raise FileNotFoundError(f"--external-scores-dir does not exist: {sdir}")
            rem_sum = json.loads((sdir / "inference_summary.json").read_text()) if (sdir / "inference_summary.json").is_file() else {}
            local_man = json.loads((sdir / "local_manifest.json").read_text()) if (sdir / "local_manifest.json").is_file() else {}
            has_dir_meta = bool(rem_sum or local_man)
            rk_out_sum = (rem_sum.get("outputs") or {}).get("ranker") or {}
            dir_rk_inst = rk_out_sum.get(
                "instrument_override", rem_sum.get("ranker_instrument_override", local_man.get("ranker_instrument_override", None))
            )
            fl_out_sum = (rem_sum.get("outputs") or {}).get("flare") or {}
            dir_fl_ss = bool(
                fl_out_sum.get("strip_stereo", rem_sum.get("flare_strip_stereo", local_man.get("flare_strip_stereo", False)))
            )
            dir_fl_inst = fl_out_sum.get(
                "instrument_override", rem_sum.get("flare_instrument_override", local_man.get("flare_instrument_override", None))
            )
            for kind, fname in (
                ("ranker", "ranker_v3_scores.parquet"),
                ("flare", "flare_v3_scores.parquet"),
                ("glacier", "glacier_v3_scores.parquet"),
            ):
                fp = sdir / fname
                if not fp.is_file():
                    continue
                df = pq.read_table(fp).to_pandas()
                for ds, grp in df.groupby("dataset", sort=False):
                    ds_s = str(ds)
                    orows = grp["orig_row"].to_numpy(np.int64).tolist()
                    keys = grp["key"].astype(str).tolist()
                    km = self.key_maps.setdefault((kind, ds_s), {})
                    for orow, k_val in zip(orows, keys):
                        prev_k = km.get(orow)
                        if prev_k is None:
                            km[orow] = k_val
                        elif prev_k != k_val:
                            raise AssertionError(
                                f"Key mismatch merging external {kind} score dir {fp} for {ds_s} "
                                f"at orig_row={orow}: got {k_val!r}, earlier {prev_k!r}"
                            )
                    for c in grp.columns:
                        if c in self._META_COLS:
                            continue
                        col_s = str(c)
                        if kind == "ranker" and has_dir_meta:
                            rm_entry = self._parse_ranker_col_meta(col_s, rk_out_sum, dir_rk_inst)
                            prev_rm = self.ranker_col_meta.get((ds_s, col_s))
                            if prev_rm is not None and prev_rm != rm_entry:
                                raise ValueError(
                                    f"Conflicting Ranker metadata for {ds_s}/{col_s} across score dirs: "
                                    f"earlier={prev_rm!r}, new={rm_entry!r} (in {fp})"
                                )
                            self.ranker_col_meta[(ds_s, col_s)] = rm_entry
                        if kind == "flare" and has_dir_meta:
                            meta_entry = self._parse_flare_col_meta(col_s, fl_out_sum, dir_fl_ss, dir_fl_inst)
                            prev_m = self.flare_col_meta.get((ds_s, col_s))
                            if prev_m is not None and prev_m != meta_entry:
                                raise ValueError(
                                    f"Conflicting FLARE metadata for {ds_s}/{col_s} across score dirs: "
                                    f"earlier={prev_m!r}, new={meta_entry!r} (in {fp})"
                                )
                            self.flare_col_meta[(ds_s, col_s)] = meta_entry
                        cm = self.col_maps.setdefault((kind, ds_s, col_s), {})
                        vals = grp[c].to_numpy()
                        for orow, v_new in zip(orows, vals.tolist()):
                            if orow in cm:
                                v_old = cm[orow]
                                if not np.isclose(
                                    float(v_old), float(v_new), equal_nan=True, rtol=0.0, atol=1e-12
                                ):
                                    raise ValueError(
                                        f"Conflicting duplicate value for {kind}/{ds_s}/{c} at orig_row={orow} "
                                        f"in {fp}: earlier={v_old}, new={v_new}"
                                    )
                            else:
                                cm[orow] = v_new

    def has_col(self, kind: str, ds: str, col: str) -> bool:
        return (kind, ds, col) in self.col_maps

    def get_flare_col_meta(self, ds: str, col: str) -> dict[str, Any] | None:
        return self.flare_col_meta.get((ds, col))

    def get_ranker_col_meta(self, ds: str, col: str) -> dict[str, Any] | None:
        return self.ranker_col_meta.get((ds, col))

    def lookup_rows(
        self,
        kind: str,
        ds: str,
        col: str,
        orig_rows: np.ndarray,
        expected_keys: np.ndarray,
        *,
        dtype: Any = np.float64,
        require_all: bool = True,
    ) -> np.ndarray:
        cm = self.col_maps.get((kind, ds, col))
        if cm is None:
            raise KeyError(f"ExternalScoreStore missing {kind}/{ds}/{col}")
        km = self.key_maps[(kind, ds)]
        n = len(orig_rows)
        out = np.zeros(n, dtype=dtype) if np.issubdtype(np.dtype(dtype), np.integer) else np.full(n, np.nan, dtype=dtype)
        missing = 0
        for i, (orow, ekey) in enumerate(zip(orig_rows.tolist(), expected_keys.tolist())):
            orow_i = int(orow)
            if orow_i not in cm:
                missing += 1
                continue
            got_k = km[orow_i]
            if got_k != str(ekey):
                raise AssertionError(
                    f"ExternalScoreStore key mismatch on {kind}/{ds} orig_row={orow_i}: got {got_k!r}, want {ekey!r}"
                )
            out[i] = cm[orow_i]
        if require_all and missing > 0:
            raise AssertionError(f"ExternalScoreStore missing {missing}/{n} required rows for {kind}/{ds}/{col}")
        return out


# ---------------------------------------------------------------------------------------------------
# Full Deduplicated External Dataset Loader (single read of candidates.parquet)
# ---------------------------------------------------------------------------------------------------

def _load_full_external_dataset(
    ds: str,
    processes: int = 12,
    *,
    score_store: ExternalScoreStore | None = None,
) -> dict[str, Any]:
    """Read full deduplicated `candidates.parquet` + priors + Fix 1 formula_llr + legacy ranker caches for `ds`."""
    tree = EVAL_RUNS / ds / "up_to_3_spectra"
    cand_dir = tree / "formula_to_isomer"
    spec_path = tree / "spectra" / "spectra.parquet"
    hide_noref = tree / "hide_noref.parquet"
    hide_twins = tree / "hide_twins.parquet"

    mols = sorted(pq.read_table(cand_dir / "molecules.parquet", columns=["molecule_id"]).column("molecule_id").to_pylist())
    n_mol = len(mols)
    accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()

    t = pq.read_table(cand_dir / "candidates.parquet", columns=stage.CANDIDATE_COLUMNS)
    fm = pc.index_in(t.column("molecule_id"), value_set=pa.array(mols, pa.string())).to_numpy().astype(np.int64)
    fk = t.column("key").combine_chunks().cast(pa.string())
    fki = pc.dictionary_encode(fk).indices.to_numpy().astype(np.int64)
    _, first = np.unique(fm * (int(fki.max()) + 1 if len(fki) else 1) + fki, return_index=True)
    rows = np.sort(first)
    mol = fm[rows]
    col = {c: t.column(c).to_numpy(zero_copy_only=False)[rows] for c in stage.CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
    keys = fk.take(pa.array(rows))
    keys_np = keys.to_numpy(zero_copy_only=False)
    del t, fm, fk, fki

    cfg = combiner.configure(CV2.DEFAULT_SET, mols, score.Q, log=lambda *a: None)
    ann = score.annotated(col)
    np_vals, _ = structure_prior.resolve_np_scores(
        cand_dir / "candidates.parquet", rows, keys=keys, np_scores=None, processes=processes,
        smiles_loader=lambda idx: stage.smiles_of(cand_dir / "candidates.parquet", idx),
    )
    share = structure_prior.share_spread(mol, ann, np_vals, float(cfg.weights["np_annotated"]), float(cfg.weights["np_pubchem_only"]))
    del np_vals
    fl = annotation_kind.flagged(col)
    flag_np = annotation_kind.spread(ann, fl, float(cfg.weights["npflag"]))
    ob = annotation_kind.obtainable(keys, OBTAINABLE_PATH)
    flag_obt = annotation_kind.spread(ann, ob, float(cfg.weights["npobt"]))
    prior = score.prior(
        ann, mol, col["pmid_count"], col["patent_count"], cfg.lam, score.Q, n_mol,
        n_taxa=col["n_taxa"], organism=0.0, spread=share * flag_np * flag_obt,
    )
    is_ans_all = np.array([keys_np[i] in accepted.get(mols[mol[i]], ()) for i in range(len(mol))], dtype=bool)
    fllr_v1 = col["formula_llr"].astype(np.float64)
    fllr_f3 = S4E.compute_fix3_formula_llr_on_pack(mols, mol, col["formula_key"].astype(np.uint64), fllr_v1, spec_path, processes=processes)

    # Legacy ranker caches for ens4 & t2_cross (fall back to score_store when old worktree caches were pruned)
    legacy_cos_by_preset: dict[str, dict[str, np.ndarray]] = {}
    for preset_short, preset_name in (("fe", "formate_equal"), ("ma", "multi_adduct")):
        p_map: dict[str, np.ndarray] = {}
        for tag, cdir_k in LEGACY_RANKER_TAGS.items():
            cpath = COSINE_DIRS[cdir_k] / ds
            if (cpath / "record.json").is_file():
                p_map[tag] = cosine_cache.Cache(cpath).combine(preset_name, pooling="weighted-mean")[rows]
            elif score_store is not None and score_store.has_col("ranker", ds, f"cos_{tag}_{preset_short}"):
                p_map[tag] = score_store.lookup_rows(
                    "ranker", ds, f"cos_{tag}_{preset_short}", rows, keys_np, dtype=np.float64,
                )
            else:
                raise FileNotFoundError(
                    f"Missing legacy ranker cosine cache {cpath} and score_store column cos_{tag}_{preset_short} for {ds}"
                )
        legacy_cos_by_preset[preset_short] = p_map

    # Exact Wave D (`t2_cross`) shortlist
    s67t_dir = COSINE_DIRS["sim67_timstof"] / ds
    if (s67t_dir / "record.json").is_file():
        table_t2 = cfg.ranker.get("adduct_weights_table")
        pooling_t2 = cfg.ranker["pooling"]
        c_s67_t2 = cosine_cache.Cache(COSINE_DIRS["sim67"] / ds).combine(table_t2, pooling=pooling_t2)[rows]
        c_s67t_t2 = cosine_cache.Cache(s67t_dir).combine(table_t2, pooling=pooling_t2)[rows]
        c_f30_t2 = cosine_cache.Cache(COSINE_DIRS["final30B"] / ds).combine(table_t2, pooling=pooling_t2)[rows]
        raw_t2 = np.mean(np.stack([c_s67t_t2, c_s67_t2, c_f30_t2]), axis=0)
        cos_t2, without_cos, _ = scorers.fill_missing_cosines(raw_t2, mol, n_mol)
        cfg_t2 = cfg
        if without_cos.any():
            cfg_t2, cos_t2 = combiner.no_cosine_rule(cfg_t2, without_cos, cos_t2, mol)
        sw = cfg_t2.shortlist_weights
        s1_t2 = score.terms(
            ann, mol, fllr_v1, col["pmid_count"], col["patent_count"],
            sw["a"], sw["lambda"], score.Q, n_mol, cosine=cos_t2, b=sw["b"],
            n_taxa=col["n_taxa"], organism=0.0, spread=share,
        )["score"]
        short_t2 = shortlist.rows(mol, s1_t2, col["formula_rank"], cfg_t2.shortlist, first=None)
        centre_t2 = shortlist.centring_weights(mol, short_t2, s1_t2, cfg_t2.centring)
    else:
        saved_bundle = ROOT / "build" / "v31_eval" / "final_v31" / "ext_bundle_ranker" / "ext_full_candidates.parquet"
        if not saved_bundle.is_file():
            raise FileNotFoundError(f"Missing {s67t_dir} and saved exact shortlist bundle {saved_bundle}")
        if cfg.centring != shortlist.EQUAL:
            raise RuntimeError(f"Saved shortlist fallback requires equal centring, got {cfg.centring!r}")
        bt = pq.read_table(
            saved_bundle,
            columns=["dataset", "orig_row", "key", "in_shortlist"],
            filters=[("dataset", "==", ds)],
        ).to_pandas()
        bt_orow = bt["orig_row"].to_numpy(np.int64)
        bt_key = bt["key"].astype(str).to_numpy(object)
        if len(bt_orow) != len(rows) or not np.array_equal(bt_orow, rows) or not np.array_equal(bt_key, keys_np.astype(str)):
            raise AssertionError(f"Saved shortlist bundle {saved_bundle} does not match canonical {ds} rows/keys")
        short_t2 = np.flatnonzero(bt["in_shortlist"].to_numpy(bool)).astype(np.int64)
        centre_t2 = np.ones(len(short_t2), dtype=np.float64)

    return {
        "ds": ds,
        "cand_dir": cand_dir,
        "spec_path": spec_path,
        "hide_noref": hide_noref,
        "hide_twins": hide_twins,
        "mols": mols,
        "n_mol": n_mol,
        "accepted": accepted,
        "rows": rows,
        "mol": mol,
        "col": col,
        "keys": keys,
        "keys_np": keys_np,
        "ann": ann,
        "share": share,
        "flag_np": flag_np,
        "flag_obt": flag_obt,
        "prior": prior,
        "is_ans": is_ans_all,
        "fllr_v1": fllr_v1,
        "fllr_f3": fllr_f3,
        "cfg": cfg,
        "legacy_cos": legacy_cos_by_preset,
        "short_t2": short_t2,
        "centre_t2": centre_t2,
    }


def _resolve_arrangement_ranker_full(
    arr: dict[str, Any],
    full_ds: dict[str, Any],
    score_store: ExternalScoreStore | None,
    *,
    live_cpu_cache: dict[tuple[str, str, str, str | None], np.ndarray] | None = None,
    processes: int = 8,
    threads: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve an arrangement's full-candidate ranker cosines `(cos_filled, without_cosine)` on `full_ds`."""
    ds = full_ds["ds"]
    rk = arr["ranker"]
    preset = str(rk["preset"])
    preset_name = DEV3.PRESET_SHORT_TO_NAME[preset]
    cmode = str(rk["combine_mode"])
    rk_inst = validate_instrument_override(rk.get("instrument_override"))
    parts: list[np.ndarray] = []
    stds: list[float] = []
    has_all_stds = True

    # Fail-fast uniform preset & instrument_override pre-check BEFORE loading or scoring any checkpoint
    for ck in rk["checkpoints"]:
        ck_preset = str(ck.get("preset") or preset)
        if ck_preset != preset:
            raise RuntimeError(
                f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} checkpoint {ck.get('tag')!r} has "
                f"preset={ck_preset!r} != ensemble preset={preset!r}"
            )
        if "instrument_override" in ck and ck["instrument_override"] != rk_inst:
            raise RuntimeError(
                f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} checkpoint {ck.get('tag')!r} has "
                f"instrument_override={ck['instrument_override']!r} != ensemble instrument_override={rk_inst!r}"
            )

    for ck in rk["checkpoints"]:
        tag = str(ck["tag"])
        if tag in LEGACY_RANKER_TAGS:
            arr_c = full_ds["legacy_cos"][preset][tag]
        else:
            base_col = f"cos_{tag}_{preset}"
            inst_col = f"cos_{tag}_inst_{INSTRUMENT_OVERRIDE_SLUGS[rk_inst]}_{preset}" if rk_inst is not None else None
            chosen_col: str | None = None
            if score_store is not None:
                if rk_inst is not None:
                    if inst_col is not None and score_store.has_col("ranker", ds, inst_col):
                        rm = score_store.get_ranker_col_meta(ds, inst_col)
                        if rm is None:
                            raise RuntimeError(
                                f"Ranker metadata missing for {arr['id']!r}/{tag} ({inst_col}): refusing unverified "
                                f"precomputed column for instrument_override={rk_inst!r}"
                            )
                        if rm["instrument_override"] != rk_inst:
                            raise RuntimeError(
                                f"Ranker metadata mismatch for {arr['id']!r}/{tag} ({inst_col}): "
                                f"store={rm!r}, locked={{'instrument_override': {rk_inst!r}}}"
                            )
                        chosen_col = inst_col
                    elif score_store.has_col("ranker", ds, base_col):
                        rm = score_store.get_ranker_col_meta(ds, base_col)
                        if rm is None:
                            raise RuntimeError(
                                f"Ranker metadata missing for {arr['id']!r}/{tag} ({base_col}): refusing unverified "
                                f"precomputed column for instrument_override={rk_inst!r}"
                            )
                        if rm["instrument_override"] == rk_inst:
                            chosen_col = base_col
                        else:
                            log(
                                f"  [{ds}] Skipping precomputed {base_col} (inst={rm['instrument_override']}) "
                                f"for {arr['id']!r}/{tag} requiring instrument_override={rk_inst!r}; falling back to CPU scorer."
                            )
                else:
                    if score_store.has_col("ranker", ds, base_col):
                        rm = score_store.get_ranker_col_meta(ds, base_col)
                        if rm is None:
                            raise RuntimeError(
                                f"Ranker metadata missing for {arr['id']!r}/{tag} ({base_col}): refusing unverified "
                                f"precomputed column (require inference_summary.json/local_manifest.json for "
                                f"instrument_override=None)"
                            )
                        if rm["instrument_override"] is not None:
                            raise RuntimeError(
                                f"Ranker metadata mismatch for {arr['id']!r}/{tag} ({base_col}): "
                                f"store={rm!r}, locked={{'instrument_override': None}}"
                            )
                        chosen_col = base_col
            if chosen_col is not None and score_store is not None:
                arr_c = score_store.lookup_rows(
                    "ranker", ds, chosen_col, full_ds["rows"], full_ds["keys_np"], dtype=np.float64, require_all=True,
                )
            else:
                # CPU fallback if not precomputed on Colab (keyed by ds so casmi2022 & casmi2017 never collide)
                cache_k = (ds, str(ck["path"]), preset, rk_inst)
                if live_cpu_cache is not None and cache_k in live_cpu_cache:
                    arr_c = live_cpu_cache[cache_k]
                else:
                    log(f"  [CPU fallback] scoring ranker {tag} ({preset}, inst={rk_inst}) on full {ds} ({len(full_ds['rows']):,} rows)...")
                    from pipeline.isomer_rank import contrastive
                    r_obj = contrastive.Ranker(Path(ck["path"]), expected_sha256=ck["sha256"], threads=threads, device="cpu", log=log)
                    spec_r = stage.read_spectra(full_ds["spec_path"], full_ds["mols"], ranker_columns=True)
                    smis = stage.smiles_of(full_ds["cand_dir"] / "candidates.parquet", full_ds["rows"]).astype(str).tolist()
                    uniq_s = sorted(set(smis))
                    s2i = {s: i for i, s in enumerate(uniq_s)}
                    kc = np.fromiter((s2i[s] for s in smis), dtype=np.int64, count=len(smis))
                    res = contrastive.cosines(
                        r_obj, full_ds["mol"], kc, lambda codes: [uniq_s[int(x)] for x in codes],
                        spec_r, full_ds["n_mol"], weights=preset_name, processes=processes, log=log,
                        instrument_override=rk_inst,
                    )
                    arr_c = res["cosine"]
                    if live_cpu_cache is not None:
                        live_cpu_cache[cache_k] = arr_c
        parts.append(arr_c)
        if ck.get("within_mol_std") is not None:
            stds.append(float(ck["within_mol_std"]))
        else:
            has_all_stds = False

    if cmode == "calibrated_mean":
        explicit_scales = rk.get("scales")
        if explicit_scales is not None and len(explicit_scales) == len(parts):
            scaled = [np.asarray(p, dtype=np.float64) * float(sc) for p, sc in zip(parts, explicit_scales)]
            comb = np.mean(np.stack(scaled, axis=0), axis=0)
        elif has_all_stds:
            comb, _ = DEV3.combine_ranker_parts(parts, full_ds["mol"], mode="calibrated_mean", stds=stds)
        else:
            raise RuntimeError(
                f"STRICT ZERO-LEAKAGE: arrangement {arr['id']!r} uses ranker combine_mode='calibrated_mean' "
                "without dev-locked scales or checkpoint calibration within_mol_std (refusing to fit scales on CASMI!)"
            )
    else:
        comb, _ = DEV3.combine_ranker_parts(parts, full_ds["mol"], mode=cmode, n_molecules=full_ds["n_mol"])
    cos_f, without_cos, _ = scorers.fill_missing_cosines(comb, full_ds["mol"], full_ds["n_mol"])
    return cos_f, without_cos


def _build_arrangement_live_shortlist(
    arr: dict[str, Any],
    full_ds: dict[str, Any],
    rk_full: np.ndarray,
    without_cos: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute an arrangement's LIVE K=100 shortlist and centring weights on full `candidates.parquet`."""
    cfg = full_ds["cfg"]
    sw = cfg.shortlist_weights
    with_s4 = bool(arr.get("with_s4", True))
    fllr = full_ds["fllr_f3"] if with_s4 else full_ds["fllr_v1"]
    spread = (full_ds["share"] * full_ds["flag_np"] * full_ds["flag_obt"]) if with_s4 else full_ds["share"]
    rk_s1 = np.where(without_cos[full_ds["mol"]], 0.0, rk_full) if without_cos is not None else rk_full
    s1 = score.terms(
        full_ds["ann"], full_ds["mol"], fllr, full_ds["col"]["pmid_count"], full_ds["col"]["patent_count"],
        sw["a"], sw["lambda"], score.Q, full_ds["n_mol"], cosine=rk_s1, b=sw["b"],
        n_taxa=full_ds["col"]["n_taxa"], organism=0.0, spread=spread,
    )["score"]
    sl = shortlist.rows(full_ds["mol"], s1, full_ds["col"]["formula_rank"], cfg.shortlist, first=None)
    centre = shortlist.centring_weights(full_ds["mol"], sl, s1, cfg.centring)
    return sl, centre


def resolve_glacier_channel_on_shortlist(
    gl: dict[str, Any],
    ds: str,
    spec_path: Path,
    mols: list[str],
    mol_short: np.ndarray,
    sl_orig: np.ndarray,
    sl_keys: np.ndarray,
    sl_smis: np.ndarray,
    score_store: ExternalScoreStore | None,
    *,
    processes: int = 12,
    threads: int = 8,
    pos_store_paths: list[Path] | None = None,
    neg_store_paths: list[Path] | None = None,
) -> np.ndarray:
    """Resolve GLACIER shortlist similarity for ANY `(pos, neg)` combination (v3, v2, or mixed).

    1. Checks `score_store` FIRST (including when BOTH pos & neg are `glacier_v2`).
    2. For `glacier_v2_pos` / `glacier_v2_neg` not pre-scored in `score_store`: reads cached hits from
       `GLACIER_V2_CASMI_*_STORE` and falls back cleanly to `simulated.simulate_missing_multi` using the
       SHA-256-verified checkpoint for any live-shortlist cache misses instead of raising `AssertionError`.
    """
    from pipeline.glacier import timstof
    from pipeline.isomer_rank import simulated

    n_mol = len(mols)
    n_sl = len(mol_short)
    mol_sl = np.asarray(mol_short, dtype=np.int64)
    smis_sl = np.asarray(sl_smis, dtype=object)
    empty_sim = (np.zeros(0, np.float64), np.zeros(0, np.float64))

    p_tag = str(gl["pos_tag"])
    p_mode_str = str(gl["pos_mode"])
    p_mode = "ae" if p_mode_str == "adduct_energy" else "mh"

    n_tag = str(gl["neg_tag"])
    neg_mode_str = str(gl.get("neg_mode") or "adduct_energy")
    neg_null_str = str(gl.get("neg_null_energy") or ("inherit" if neg_mode_str == "inherit" else "35ev"))
    if neg_mode_str in ("inherit", "35ev"):
        neg_mode_str = "adduct_energy"
    n_mode = "inh" if neg_null_str == "inherit" else "35ev"

    # --- Positive side ---
    if score_store is not None and score_store.has_col("glacier", ds, f"g3p_{p_tag}_{p_mode}"):
        gp = score_store.lookup_rows("glacier", ds, f"g3p_{p_tag}_{p_mode}", sl_orig, sl_keys, dtype=np.float64)
        gp_n = score_store.lookup_rows("glacier", ds, f"g3p_{p_tag}_{p_mode}_n", sl_orig, sl_keys, dtype=np.int16)
    elif gl.get("pos_checkpoint"):
        pos_ckpt_p = Path(str(gl["pos_checkpoint"]))
        pos_sha = str(gl["pos_sha256"])
        if p_mode_str == "adduct_energy":
            caps_p = timstof.checkpoint_capabilities(pos_ckpt_p)
            eff_pos_adducts = (
                tuple(caps_p["supported_adducts"])
                if caps_p["supported_adducts"]
                else (timstof.POS_V3_SUPPORTED_ADDUCTS if caps_p["pos_adduct_channels"] else None)
            )
            eff_pos_preserve = bool(caps_p["pos_adduct_channels"])
        else:
            eff_pos_adducts = None
            eff_pos_preserve = False

        q_all_p, _ = simulated.query_spectra_routed(
            spec_path, mols, null_policy="merge204060", merge_mode="bpi",
            energy_match=True, neg_mode="adduct_energy", neg_instrument="timsTOF",
            pos_mode=p_mode_str, pos_adducts=eff_pos_adducts, pos_preserve_adduct_ions=eff_pos_preserve,
        )
        q_p = {mc: [e for e in es if e[4] != "N"] for mc, es in q_all_p.items() if any(e[4] != "N" for e in es)}

        need_by_setting: dict[tuple[str, float, str], set[str]] = {}
        for mc, sv in zip(mol_sl.tolist(), smis_sl.tolist()):
            s_str = str(sv)
            for ent in q_p.get(mc, ()):
                ad = ent[6] if (p_mode_str == "adduct_energy" and len(ent) >= 7 and ent[6] is not None) else "[M+H]+"
                for ev, _ in ent[5]:
                    need_by_setting.setdefault((ad, float(ev), "timsTOF"), set()).add(s_str)

        sims_by_setting: dict[tuple[str, float, str], dict] = {}
        miss_jobs: dict[tuple[str, float, str], list[str]] = {}
        use_v2_pos_stores = (
            pos_store_paths
            if pos_store_paths is not None
            else ([CV2.GLACIER_V2_CASMI_POS_STORE] if (p_tag == "glacier_v2_pos" and p_mode_str == "mh" and CV2.GLACIER_V2_CASMI_POS_STORE.is_dir()) else [])
        )
        for k, need in sorted(need_by_setting.items()):
            got: dict = {}
            if use_v2_pos_stores:
                got = simulated.store_lookup(
                    use_v2_pos_stores, need, glacier_sha256=pos_sha,
                    log=lambda *a: None, adduct=k[0], energy=k[1], instrument=k[2],
                )
            miss = need - set(got)
            sim_miss = sorted(s for s in miss if timstof.simulable_smiles(s, adduct=k[0]) is not None)
            if sim_miss:
                miss_jobs[k] = sim_miss
            for s in miss - set(sim_miss):
                got[s] = empty_sim
            sims_by_setting[k] = got

        if miss_jobs:
            n_miss = sum(len(v) for v in miss_jobs.values())
            log(f"  [{ds}] GLACIER pos ({p_tag}/{p_mode_str}) live cache-miss fallback: simulating {n_miss:,} job(s) across {len(miss_jobs)} setting(s)...")
            simmed, _ = simulated.simulate_missing_multi(
                miss_jobs, pos_ckpt_p, expected_sha256=pos_sha,
                processes=max(1, min(int(processes), 4) // max(1, int(threads))),
                threads=int(threads), log=log, device="cpu", batch_size=64,
            )
            for k, d_sim in simmed.items():
                sims_by_setting.setdefault(k, {}).update(d_sim)
            for k, sm_list in miss_jobs.items():
                for s in sm_list:
                    sims_by_setting[k].setdefault(s, empty_sim)

        gp = np.full(n_sl, np.nan, dtype=np.float64)
        has_p = np.array([mc in q_p for mc in mol_sl.tolist()], dtype=bool)
        if has_p.any():
            if p_mode_str == "adduct_energy":
                pos_sims_by_key = {(k[0], float(k[1])): d for k, d in sims_by_setting.items()}
                gp[has_p] = simulated.routed_cosines(
                    mol_sl[has_p], smis_sl[has_p], q_p, {}, {},
                    pos_sims_by_key=pos_sims_by_key, metric="hybrid", entropy_weight=0.5,
                    processes=min(int(processes), 4),
                )
            else:
                pos_sims_by_e = {float(k[1]): d for k, d in sims_by_setting.items() if k[0] == "[M+H]+"}
                gp[has_p] = simulated.routed_cosines(
                    mol_sl[has_p], smis_sl[has_p], q_p, pos_sims_by_e, {},
                    metric="hybrid", entropy_weight=0.5, processes=min(int(processes), 4),
                )
        np_m = np.array([len(q_p.get(i, ())) for i in range(n_mol)], dtype=np.int16)
        gp_n = np.where(np.isfinite(gp), np_m[mol_sl], 0).astype(np.int16)
    else:
        raise KeyError(f"ExternalScoreStore missing GLACIER pos column g3p_{p_tag}_{p_mode} for {ds}")

    # --- Negative side ---
    if score_store is not None and score_store.has_col("glacier", ds, f"g3n_{n_tag}_{n_mode}"):
        gn = score_store.lookup_rows("glacier", ds, f"g3n_{n_tag}_{n_mode}", sl_orig, sl_keys, dtype=np.float64)
        gn_n = score_store.lookup_rows("glacier", ds, f"g3n_{n_tag}_{n_mode}_n", sl_orig, sl_keys, dtype=np.int16)
    elif gl.get("neg_checkpoint"):
        neg_ckpt_p = Path(str(gl["neg_checkpoint"]))
        neg_sha = str(gl["neg_sha256"])
        caps_n = timstof.checkpoint_capabilities(neg_ckpt_p)
        eff_neg_preserve = bool(caps_n["adduct_ion_channels"])
        q_all_n, _ = simulated.query_spectra_routed(
            spec_path, mols, null_policy="merge204060", merge_mode="bpi",
            energy_match=True, neg_mode=neg_mode_str, neg_instrument="timsTOF",
            neg_null_policy=neg_null_str, neg_preserve_adduct_ions=eff_neg_preserve,
            pos_mode="mh",
        )
        q_n = {mc: [e for e in es if e[4] == "N"] for mc, es in q_all_n.items() if any(e[4] == "N" for e in es)}

        need_k: dict[tuple[str, float, str], set[str]] = {}
        for mc, sv in zip(mol_sl.tolist(), smis_sl.tolist()):
            s_str = str(sv)
            for ent in q_n.get(mc, ()):
                neg_ad = ent[6] if len(ent) >= 7 and ent[6] is not None else "[M-H]-"
                neg_inst = ent[7] if len(ent) >= 8 and ent[7] is not None else "timsTOF"
                for ev, _ in ent[5]:
                    need_k.setdefault((neg_ad, float(ev), neg_inst), set()).add(s_str)

        neg_sims_k: dict[tuple[str, float, str], dict] = {}
        miss_jobs_n: dict[tuple[str, float, str], list[str]] = {}
        use_v2_neg_stores = (
            neg_store_paths
            if neg_store_paths is not None
            else ([CV2.GLACIER_V2_CASMI_NEG_STORE] if (n_tag == "glacier_v2_neg" and CV2.GLACIER_V2_CASMI_NEG_STORE.is_dir()) else [])
        )
        for k, need in sorted(need_k.items()):
            got = {}
            if use_v2_neg_stores:
                got = simulated.store_lookup(
                    use_v2_neg_stores, need, glacier_sha256=neg_sha,
                    log=lambda *a: None, adduct=k[0], energy=k[1], instrument=k[2],
                )
            miss = need - set(got)
            sim_miss = sorted(s for s in miss if timstof.simulable_smiles(s, adduct=k[0]) is not None)
            if sim_miss:
                miss_jobs_n[k] = sim_miss
            for s in miss - set(sim_miss):
                got[s] = empty_sim
            neg_sims_k[k] = got

        if miss_jobs_n:
            n_miss = sum(len(v) for v in miss_jobs_n.values())
            log(f"  [{ds}] GLACIER neg ({n_tag}/{neg_null_str}) live cache-miss fallback: simulating {n_miss:,} job(s) across {len(miss_jobs_n)} setting(s)...")
            simmed_n, _ = simulated.simulate_missing_multi(
                miss_jobs_n, neg_ckpt_p, expected_sha256=neg_sha,
                processes=max(1, min(int(processes), 4) // max(1, int(threads))),
                threads=int(threads), log=log, device="cpu", batch_size=64,
            )
            for k, d_sim in simmed_n.items():
                neg_sims_k.setdefault(k, {}).update(d_sim)
            for k, sm_list in miss_jobs_n.items():
                for s in sm_list:
                    neg_sims_k[k].setdefault(s, empty_sim)

        gn = np.full(n_sl, np.nan, dtype=np.float64)
        has_n = np.array([mc in q_n for mc in mol_sl.tolist()], dtype=bool)
        if has_n.any():
            gn[has_n] = simulated.routed_cosines(
                mol_sl[has_n], smis_sl[has_n], q_n, {}, {},
                neg_sims_by_key=neg_sims_k, metric="hybrid", entropy_weight=0.5,
                processes=min(int(processes), 4),
            )
        nn_m = np.array([len(q_n.get(i, ())) for i in range(n_mol)], dtype=np.int16)
        gn_n = np.where(np.isfinite(gn), nn_m[mol_sl], 0).astype(np.int16)
    else:
        raise KeyError(f"ExternalScoreStore missing GLACIER neg column g3n_{n_tag}_{n_mode} for {ds}")

    return IV3.compose_glacier_pos_neg(gp, gp_n, gn, gn_n)


def resolve_flare_slot_scores(
    arr_id: str,
    slot_name: str,
    slot_info: dict[str, Any],
    fl_spec: dict[str, Any],
    ds: str,
    mol_full: np.ndarray,
    sl_idx: np.ndarray,
    sl_orig: np.ndarray,
    sl_keys: np.ndarray,
    sl_smis: np.ndarray,
    spec_r: Any,
    n_mol: int,
    score_store: ExternalScoreStore | None,
    *,
    threads: int = 8,
    processes: int = 8,
    log_fn: Any = log,
) -> np.ndarray:
    """Resolve one locked FLARE slot on `sl_idx`, respecting `strip_stereo` and `instrument_override`."""
    fl_mode = str(fl_spec.get("flare_mode") or fl_spec["mode"])
    col_mid = "maxsim" if fl_mode == "maxsim" else "score"
    fl_ss = bool(fl_spec.get("strip_stereo", False))
    fl_inst = validate_instrument_override(fl_spec.get("instrument_override", None))
    has_native_ss = "ckpt_strip_stereo" in slot_info
    native_ss = bool(slot_info.get("ckpt_strip_stereo", False))
    exp_slot_ss = (native_ss or fl_ss) if has_native_ss else fl_ss
    if "strip_stereo" in slot_info and bool(slot_info["strip_stereo"]) != exp_slot_ss:
        raise RuntimeError(
            f"STRICT DEPLOYABILITY LOCK: arrangement {arr_id!r} FLARE slot {slot_name!r} strip_stereo "
            f"{slot_info['strip_stereo']!r} != {exp_slot_ss!r} "
            f"(ckpt_strip_stereo={native_ss!r}, arrangement strip_stereo={fl_ss!r})"
        )
    slot_ss = bool(slot_info.get("strip_stereo", exp_slot_ss))
    if "instrument_override" in slot_info and slot_info["instrument_override"] != fl_inst:
        raise RuntimeError(
            f"STRICT DEPLOYABILITY LOCK: arrangement {arr_id!r} FLARE slot {slot_name!r} instrument_override "
            f"{slot_info['instrument_override']!r} != {fl_inst!r}"
        )
    slot_ckpts = slot_info.get("checkpoints") or []
    if len(slot_ckpts) != 1:
        raise RuntimeError(
            f"STRICT DEPLOYABILITY LOCK: arrangement {arr_id!r} FLARE slot {slot_name!r} has "
            f"{len(slot_ckpts)} checkpoint(s); production stage.py requires EXACTLY 1 checkpoint per slot"
        )
    aw_to_short = {"legacy": "legacy", "formate_equal": "fe", "multi_adduct": "ma"}
    suf = aw_to_short[str(slot_info["adduct_weights"])]
    ck = slot_ckpts[0]
    t_fl = str(ck["tag"])
    base_col = f"flare_{t_fl}_{col_mid}_{suf}"
    unk_col = f"flare_{t_fl}_unkinst_{col_mid}_{suf}"
    inst_col = f"flare_{t_fl}_inst_{INSTRUMENT_OVERRIDE_SLUGS[fl_inst]}_{col_mid}_{suf}" if fl_inst is not None else None

    chosen_col: str | None = None
    if score_store is not None:
        if fl_inst is not None:
            cand_override_cols = [c for c in ([unk_col] if fl_inst == "unknown" else []) + ([inst_col] if inst_col else []) if score_store.has_col("flare", ds, c)]
            if cand_override_cols:
                cand_c = cand_override_cols[0]
                cm = score_store.get_flare_col_meta(ds, cand_c)
                if cm is None:
                    raise RuntimeError(
                        f"FLARE metadata missing for {arr_id!r}/{slot_name} ({cand_c}): refusing unverified "
                        f"precomputed column (require inference_summary.json/local_manifest.json for "
                        f"strip_stereo={slot_ss!r}, instrument_override={fl_inst!r})"
                    )
                if bool(cm["strip_stereo"]) != slot_ss or cm["instrument_override"] != fl_inst:
                    raise RuntimeError(
                        f"FLARE metadata mismatch for {arr_id!r}/{slot_name} ({cand_c}): "
                        f"store={cm!r}, locked={{'strip_stereo': {slot_ss!r}, 'instrument_override': {fl_inst!r}}}"
                    )
                chosen_col = cand_c
            elif score_store.has_col("flare", ds, base_col):
                cm = score_store.get_flare_col_meta(ds, base_col)
                if cm is None:
                    raise RuntimeError(
                        f"FLARE metadata missing for {arr_id!r}/{slot_name} ({base_col}): refusing unverified "
                        f"precomputed column (require inference_summary.json/local_manifest.json for "
                        f"strip_stereo={slot_ss!r}, instrument_override={fl_inst!r})"
                    )
                if bool(cm["strip_stereo"]) != slot_ss:
                    raise RuntimeError(
                        f"FLARE strip_stereo mismatch for {arr_id!r}/{slot_name} ({base_col}): "
                        f"store={cm['strip_stereo']!r}, locked={slot_ss!r}"
                    )
                if cm["instrument_override"] == fl_inst:
                    chosen_col = base_col
                else:
                    log_fn(
                        f"  [{ds}] Skipping precomputed {base_col} (inst={cm['instrument_override']}) "
                        f"for {arr_id!r}/{slot_name} requiring instrument_override={fl_inst!r}; falling back to CPU scorer."
                    )
        else:
            if score_store.has_col("flare", ds, base_col):
                cm = score_store.get_flare_col_meta(ds, base_col)
                if cm is None:
                    raise RuntimeError(
                        f"FLARE metadata missing for {arr_id!r}/{slot_name} ({base_col}): refusing unverified "
                        f"precomputed column (require inference_summary.json/local_manifest.json for "
                        f"strip_stereo={slot_ss!r}, instrument_override={fl_inst!r})"
                    )
                if bool(cm["strip_stereo"]) != slot_ss or cm["instrument_override"] != fl_inst:
                    raise RuntimeError(
                        f"FLARE metadata mismatch for {arr_id!r}/{slot_name} ({base_col}): "
                        f"store={cm!r}, locked={{'strip_stereo': {slot_ss!r}, 'instrument_override': {fl_inst!r}}}"
                    )
                chosen_col = base_col

    if chosen_col is not None and score_store is not None:
        return score_store.lookup_rows("flare", ds, chosen_col, sl_orig, sl_keys, dtype=np.float64)

    res_f = score_shortlist_multi(
        [Path(ck["path"])], mol_full, sl_idx, sl_smis.tolist(), spec_r, n_mol,
        adduct_weights_tables=[str(slot_info["adduct_weights"])],
        pooling="weighted-mean",
        strip_stereo=fl_ss,
        instrument_override=fl_inst,
        device="cpu", threads=threads, processes=processes, log=log_fn,
    )[0]
    info_f = res_f.get("info")
    if isinstance(info_f, dict):
        if "strip_stereo" in info_f:
            got_ss = bool(info_f["strip_stereo"])
            if got_ss != slot_ss:
                raise RuntimeError(
                    f"STRICT DEPLOYABILITY LOCK: CPU fallback for {arr_id!r}/{slot_name} ran with "
                    f"strip_stereo={got_ss!r} != locked slot strip_stereo={slot_ss!r}"
                )
        if "instrument_override" in info_f and info_f["instrument_override"] != fl_inst:
            raise RuntimeError(
                f"STRICT DEPLOYABILITY LOCK: CPU fallback for {arr_id!r}/{slot_name} ran with "
                f"instrument_override={info_f['instrument_override']!r} != locked {fl_inst!r}"
            )
    return res_f["flare_maxsim" if col_mid == "maxsim" else "flare_score"]


def _resolve_arrangement_iceberg_backfill(
    arr: dict[str, Any],
    comb_cfg: dict[str, Any],
    spec_path: Path,
    mols: list[str],
    row_mol: np.ndarray,
    sl_idx: np.ndarray,
    sl_smis: np.ndarray,
    gl_sl: np.ndarray,
    n_rows: int,
    *,
    threads: int = 1,
    processes: int | None = None,
    simulations: list[Path] | None = None,
    cache: Path | None = None,
    log: Any = None,
) -> np.ndarray | None:
    """Resolve ICEBERG backfill channel on shortlist; fail closed whenever `iceberg_backfill=True` lacks a valid spec."""
    ice_bf = bool(arr.get("iceberg_backfill", True))
    if bool(comb_cfg.get("iceberg_backfill_into_glacier", True)) != ice_bf:
        raise RuntimeError(
            f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} iceberg_backfill={ice_bf!r} "
            f"!= combiner config iceberg_backfill_into_glacier={comb_cfg.get('iceberg_backfill_into_glacier')!r}"
        )
    ice_raw = arr.get("iceberg")
    if not ice_bf:
        if isinstance(ice_raw, dict) and ice_raw.get("checkpoint"):
            raise RuntimeError(
                f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} has iceberg_backfill=False but specifies iceberg checkpoint"
            )
        return None
    ice_spec = IV3.validate_iceberg_spec(str(arr["id"]), ice_raw)
    gl_full_tmp = np.full(int(n_rows), np.nan, dtype=np.float64)
    gl_full_tmp[sl_idx] = gl_sl
    kw: dict[str, Any] = dict(
        mode=str(ice_spec.get("mode") or "backfill"),
        glacier_scores=gl_full_tmp,
        instrument=str(ice_spec["iceberg_instrument"]),
        metric=str(ice_spec["iceberg_metric"]),
        entropy_weight=float(ice_spec["iceberg_entropy_weight"]),
        energy_match=bool(ice_spec["iceberg_energy_match"]),
        null_energy=str(ice_spec["iceberg_null_energy"]),
        max_nodes=int(ice_spec["iceberg_max_nodes"]),
        device="cpu", threads=threads, log=log,
    )
    if processes is not None:
        kw["processes"] = processes
    if simulations is not None:
        kw["simulations"] = simulations
    if cache is not None:
        kw["cache"] = cache
    ice_sl, _ = ice_scorer.score_shortlist(
        Path(ice_spec["checkpoint"]), spec_path, mols, row_mol, sl_idx, sl_smis.tolist(), **kw,
    )
    return ice_sl


def _build_external_slices_extended(ds: str, base_df: pd.DataFrame, spec_path: Path) -> dict[str, pd.Index]:
    """Build standard CASMI slices + `unseen_noref_373`, `non_mh`, `unseen_non_mh`, and `na_k`."""
    slices = EFE._external_slices(ds, base_df)
    m = base_df
    unseen = ~m["trained_on"].astype(bool)
    if ds == "casmi2022_transfer" and "key172" in slices and "pubchem_201" in slices:
        slices["unseen_noref_373"] = slices["key172"].union(slices["pubchem_201"])

    sp = pq.read_table(spec_path, columns=["molecule_id", "adduct"]).to_pandas()
    sp["na"] = sp["adduct"].map(norm_adduct)
    ads_by = sp.groupby("molecule_id")["na"].agg(set).to_dict()
    has_non_mh = np.array([any(a != "[M+H]+" for a in ads_by.get(mid, ())) for mid in m.index.tolist()], dtype=bool)
    has_na_k = np.array([bool(ads_by.get(mid, set()) & NA_K_ADDUCTS) for mid in m.index.tolist()], dtype=bool)
    if has_non_mh.any():
        slices["non_mh"] = m.index[has_non_mh]
    if (unseen & has_non_mh).any():
        slices["unseen_non_mh"] = m.index[unseen & has_non_mh]
    if has_na_k.any():
        slices["na_k"] = m.index[has_na_k]
    return slices


# ---------------------------------------------------------------------------------------------------
# Fast Colab L4 External Bundle Preparation (`--prepare-external-bundle`)
# ---------------------------------------------------------------------------------------------------

def summarize_bundle_flare_flags(locked: dict[str, Any], stage_kind: str) -> dict[str, Any]:
    """Summarize locked arrangements' FLARE/ICEBERG flags and recommended Colab CLI flags (with mixed-flag warnings)."""
    rec_ckpts: dict[str, dict[str, str]] = {"ranker": {}, "flare": {}, "glacier_pos": {}, "glacier_neg": {}}
    arr_flags: list[dict[str, Any]] = []
    rk_inst_vals: set[str | None] = set()
    fl_ss_vals: set[bool] = set()
    fl_inst_vals: set[str | None] = set()
    any_ice_bf = False
    for arr in locked["arrangements"]:
        rk_a = arr.get("ranker") or {}
        rk_inst_a = rk_a.get("instrument_override", None)
        fl_a = arr.get("flare") or {}
        fl_ss_a = bool(fl_a.get("strip_stereo", False))
        fl_inst_a = fl_a.get("instrument_override", None)
        ice_bf_a = bool(arr.get("iceberg_backfill", True))
        any_ice_bf = any_ice_bf or ice_bf_a
        arr_flags.append({
            "id": arr["id"],
            "with_s4": bool(arr.get("with_s4", True)),
            "iceberg_backfill": ice_bf_a,
            "ranker_instrument_override": rk_inst_a,
            "flare_strip_stereo": fl_ss_a,
            "flare_instrument_override": fl_inst_a,
        })
        if stage_kind == "ranker":
            non_legacy_rk = [
                ck for ck in (rk_a.get("checkpoints") or ())
                if str(ck["tag"]) not in LEGACY_RANKER_TAGS
            ]
            if non_legacy_rk:
                rk_inst_vals.add(rk_inst_a)
            for ck in non_legacy_rk:
                rec_ckpts["ranker"][str(ck["tag"])] = str(ck["path"])
        else:
            gl = arr.get("glacier") or {}
            if gl.get("pos_tag") and gl.get("pos_checkpoint"):
                rec_ckpts["glacier_pos"][str(gl["pos_tag"])] = str(gl["pos_checkpoint"])
            if gl.get("neg_tag") and gl.get("neg_checkpoint"):
                rec_ckpts["glacier_neg"][str(gl["neg_tag"])] = str(gl["neg_checkpoint"])
            fl_slots_a = fl_a.get("slots") or {}
            if fl_slots_a:
                fl_ss_vals.add(fl_ss_a)
                fl_inst_vals.add(fl_inst_a)
            for slot_info in fl_slots_a.values():
                for ck in slot_info.get("checkpoints") or ():
                    rec_ckpts["flare"][str(ck["tag"])] = str(ck["path"])

    warnings: list[str] = []
    rec_ranker_cli: list[str] = []
    if len(rk_inst_vals) == 1:
        only_rk = next(iter(rk_inst_vals))
        if only_rk is not None:
            rec_ranker_cli.extend(["--ranker-instrument-override", str(only_rk)])
    elif len(rk_inst_vals) > 1:
        non_none_rk = sorted(str(v) for v in rk_inst_vals if v is not None)
        if None in rk_inst_vals:
            rec_ranker_cli.extend(["--ranker-also-inst-overrides", ",".join(non_none_rk)])
        else:
            rec_ranker_cli.extend(["--ranker-instrument-override", non_none_rk[0]])
            if len(non_none_rk) > 1:
                rec_ranker_cli.extend(["--ranker-also-inst-overrides", ",".join(non_none_rk[1:])])

    rec_flare_cli: list[str] = []
    if fl_ss_vals == {True}:
        rec_flare_cli.append("--flare-strip-stereo")
    elif len(fl_ss_vals) > 1:
        warnings.append(
            "Locked arrangements mix flare_strip_stereo=True and flare_strip_stereo=False: "
            "run TWO separate Colab FLARE passes (one with --flare-strip-stereo and one without, "
            "into separate --external-scores-dir directories) rather than one combined pass."
        )
    if fl_inst_vals == {None, "unknown"}:
        rec_flare_cli.append("--flare-also-unknown-inst")
    elif len(fl_inst_vals) == 1:
        only_inst = next(iter(fl_inst_vals))
        if only_inst is not None:
            rec_flare_cli.extend(["--flare-instrument-override", str(only_inst)])
    elif len(fl_inst_vals) > 1:
        non_none_fl = sorted(str(v) for v in fl_inst_vals if v is not None)
        if None in fl_inst_vals:
            rec_flare_cli.extend(["--flare-also-inst-overrides", ",".join(non_none_fl)])
        else:
            rec_flare_cli.extend(["--flare-instrument-override", non_none_fl[0]])
            if len(non_none_fl) > 1:
                rec_flare_cli.extend(["--flare-also-inst-overrides", ",".join(non_none_fl[1:])])

    return {
        "arrangement_flags": arr_flags,
        "any_iceberg_backfill": any_ice_bf,
        "ranker_instrument_override_values": [v for v in sorted(rk_inst_vals, key=lambda x: "" if x is None else str(x))],
        "recommended_colab_ranker_flags": rec_ranker_cli,
        "flare_strip_stereo_values": sorted(fl_ss_vals),
        "flare_strip_stereo_mixed": len(fl_ss_vals) > 1,
        "flare_instrument_override_values": [v for v in sorted(fl_inst_vals, key=lambda x: "" if x is None else str(x))],
        "recommended_colab_flare_flags": rec_flare_cli,
        "warnings": warnings,
        "recommended_colab_checkpoints": {k: v for k, v in rec_ckpts.items() if v},
    }


def prepare_external_bundle(
    locked: dict[str, Any],
    bundle_out: Path,
    *,
    stage_kind: str = "shortlist",
    ranker_scores_dirs: list[Path] | None = None,
    processes: int = 12,
    threads: int = 8,
) -> dict[str, Any]:
    """Export locked CASMI 2022 + CASMI 2017 candidate & spectra bundle for ~1.5-min Colab L4 inference."""
    bundle_out = Path(bundle_out)
    bundle_out.mkdir(parents=True, exist_ok=True)
    score_store = ExternalScoreStore(ranker_scores_dirs) if ranker_scores_dirs else None
    live_cpu_cache: dict[tuple[str, str, str, str | None], np.ndarray] = {}

    cand_frames: list[pd.DataFrame] = []
    spec_frames: list[pd.DataFrame] = []
    meta_ds: dict[str, Any] = {}

    for ds in EXTERNAL_DATASETS:
        log(f"[prepare-external-bundle/{stage_kind}] Loading {ds}...")
        fds = _load_full_external_dataset(ds, processes=processes, score_store=score_store)
        mols = fds["mols"]
        names_arr = np.array(mols, dtype=object)

        if stage_kind == "ranker":
            keep_idx = np.arange(len(fds["rows"]), dtype=np.int64)
            in_sl_col = np.zeros(len(fds["rows"]), dtype=bool)
            in_sl_col[fds["short_t2"]] = True
        elif stage_kind == "cached":
            keep_idx = np.sort(fds["short_t2"])
            in_sl_col = np.ones(len(keep_idx), dtype=bool)
        elif stage_kind == "shortlist":
            union_mask = np.zeros(len(fds["rows"]), dtype=bool)
            union_mask[fds["short_t2"]] = True
            for arr in locked["arrangements"]:
                rk_full, without_cos = _resolve_arrangement_ranker_full(
                    arr, fds, score_store, live_cpu_cache=live_cpu_cache, processes=processes, threads=threads,
                )
                sl_arr, _ = _build_arrangement_live_shortlist(arr, fds, rk_full, without_cos)
                union_mask[sl_arr] = True
            keep_idx = np.flatnonzero(union_mask)
            in_sl_col = np.ones(len(keep_idx), dtype=bool)
        else:
            raise ValueError(f"Unknown --bundle-stage {stage_kind!r}; choose from ('ranker', 'shortlist', 'cached')")

        kept_orig = fds["rows"][keep_idx]
        smis = stage.smiles_of(fds["cand_dir"] / "candidates.parquet", kept_orig).astype(str)
        cand_frames.append(pd.DataFrame({
            "dataset": ds,
            "molecule_id": names_arr[fds["mol"][keep_idx]].tolist(),
            "key": fds["keys_np"][keep_idx].astype(str).tolist(),
            "orig_row": kept_orig.astype(np.int64),
            "smiles": smis.tolist(),
            "in_shortlist": in_sl_col,
        }))

        sp_cols = ["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev", "instrument_type"]
        avail = set(pq.read_schema(fds["spec_path"]).names)
        read_cols = [c for c in sp_cols if c in avail]
        sp_df = pq.read_table(fds["spec_path"], columns=read_cols, filters=[("molecule_id", "in", mols)]).to_pandas()
        sp_df.insert(0, "dataset", ds)
        if "collision_energy_ev" not in sp_df.columns:
            sp_df["collision_energy_ev"] = None
        if "instrument_type" not in sp_df.columns:
            sp_df["instrument_type"] = "timsTOF"
        spec_frames.append(sp_df)
        meta_ds[ds] = {"molecules": len(mols), "rows_exported": int(len(keep_idx)), "spectra": int(len(sp_df))}

    cand_name = {
        "ranker": "ext_full_candidates.parquet",
        "shortlist": "ext_union_shortlist_candidates.parquet",
        "cached": "ext_cached_shortlist_candidates.parquet",
    }[stage_kind]
    cand_p = bundle_out / cand_name
    spec_p = bundle_out / "ext_spectra.parquet"
    pq.write_table(pa.Table.from_pandas(pd.concat(cand_frames, ignore_index=True), preserve_index=False), cand_p, compression="zstd")
    pq.write_table(pa.Table.from_pandas(pd.concat(spec_frames, ignore_index=True), preserve_index=False), spec_p, compression="zstd")
    # Build recommended Colab inference checkpoints & FLARE flags (including glacier_v2 if used by any locked arrangement!)
    flag_summary = summarize_bundle_flare_flags(locked, stage_kind)
    for w_msg in flag_summary["warnings"]:
        log(f"WARNING [prepare-external-bundle/{stage_kind}]: {w_msg}")

    meta = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stage": stage_kind,
        "candidates": str(cand_p.resolve()),
        "spectra": str(spec_p.resolve()),
        "datasets": meta_ds,
        **flag_summary,
    }
    (bundle_out / f"ext_bundle_meta_{stage_kind}.json").write_text(json.dumps(meta, indent=2) + "\n")
    log(f"Prepared locked external bundle ({stage_kind}) -> {cand_p} & {spec_p}")
    return meta


# ---------------------------------------------------------------------------------------------------
# Main Locked One-Shot External Evaluation
# ---------------------------------------------------------------------------------------------------

def run_locked_external_evaluation(
    locked: dict[str, Any],
    dev_locked_path: Path,
    *,
    external_scores_dirs: list[Path],
    out_json: Path,
    eval_live_shortlist: bool = True,
    processes: int = 12,
    threads: int = 16,
) -> dict[str, Any]:
    """Evaluate ALL locked arrangements (1..3) in ONE pass on CASMI 2022 transfer & CASMI 2017."""
    t0 = time.monotonic()
    score_store = ExternalScoreStore(external_scores_dirs)
    ref_ext = json.loads(WAVE_D_EXT_REF.read_text())
    wd_locked = CV2.verify_dev_locked_for_external(WAVE_D_DEV_LOCKED)
    wd_comb_cfg, wd_comb_sha = scv2.load_config(Path(wd_locked["combiner_v2_path"]), expected_sha256=wd_locked["combiner_v2_sha256"])

    # Load all locked v3 combiner configs (SHA-256 already verified by enforce_locked_external_gate)
    arr_comb_cfgs: dict[str, dict[str, Any]] = {}
    for arr in locked["arrangements"]:
        cfg_a, _ = scv2.load_config(Path(arr["combiner_path"]), expected_sha256=arr["combiner_sha256"])
        arr_comb_cfgs[arr["id"]] = cfg_a

    ref = Reference()
    excl_keys = score.load_excluded_keys(E180_KEYS_PATH)
    rng = np.random.default_rng(0)
    live_cpu_cache: dict[tuple[str, str, str, str | None], np.ndarray] = {}

    report: dict[str, Any] = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "strict_locked_no_casmi_tuning": True,
        "dev_locked_v3_path": str(dev_locked_path.resolve()),
        "dev_locked_v3_sha256": IV3.file_sha256(dev_locked_path),
        "wave_d_combiner_sha256": wd_comb_sha,
        "e180_keys_sha256": IV3.file_sha256(E180_KEYS_PATH),
        "arrangements": [
            {
                "id": a["id"],
                "rationale": a.get("rationale"),
                "with_s4": a.get("with_s4"),
                "iceberg_backfill": bool(a.get("iceberg_backfill", True)),
                "ranker_instrument_override": (a.get("ranker") or {}).get("instrument_override", None),
                "flare_strip_stereo": bool((a.get("flare") or {}).get("strip_stereo", False)),
                "flare_instrument_override": (a.get("flare") or {}).get("instrument_override", None),
                "combiner_family": a.get("combiner_family"),
                "combiner_sha256": a.get("combiner_sha256"),
            }
            for a in locked["arrangements"]
        ],
        "forecast_row_summary": {},
        "datasets": {},
    }

    for ds in EXTERNAL_DATASETS:
        log(f"=== ONE-SHOT LOCKED EXTERNAL CHECK on {ds} ({len(locked['arrangements'])} arrangements) ===")
        meta_p = EXT_SLICE_META_DIR / f"locked_casmi_fe__{ds}.parquet"
        fds = _load_full_external_dataset(ds, processes=processes, score_store=score_store)
        mols = fds["mols"]
        n_mol = fds["n_mol"]
        spec_path = fds["spec_path"]
        if meta_p.is_file():
            base_df = pd.read_parquet(meta_p)
            if "case_id" in base_df.columns:
                base_df = base_df.set_index("case_id")
        else:
            pm_csv = ROOT / "pipeline" / "results" / "evaluation" / "pipeline_readings" / "per_molecule.csv"
            pm_all = pd.read_csv(pm_csv)
            base_df = pm_all[(pm_all["dataset"] == ds) & (pm_all["view"] == "up_to_3_spectra")].copy().set_index("case_id")
            base_df["no_reference_left"] = base_df["n_target_references_surviving"].fillna(0) == 0
            sp_pol = pq.read_table(spec_path, columns=["molecule_id", "adduct"]).to_pandas()
            def _mol_pol(ads: Any) -> str:
                has_p = any(str(a).strip().endswith("+") for a in ads)
                has_n = any(str(a).strip().endswith("-") for a in ads)
                return "both" if (has_p and has_n) else ("pos_only" if has_p else ("neg_only" if has_n else "none"))
            pol_map = sp_pol.groupby("molecule_id")["adduct"].agg(_mol_pol).to_dict()
            base_df["polarity"] = [pol_map.get(cid, "none") for cid in base_df.index]
        pop_index = base_df.index
        slices = _build_external_slices_extended(ds, base_df, spec_path)

        cfg_w = fds["cfg"].weights
        a_w, b_w, c_w = float(cfg_w["formula"]), float(cfg_w["cosine"]), float(cfg_w["glacier"])
        f_w, l_w_raw, an_w = float(cfg_w["frag"]), float(cfg_w["loss"]), float(cfg_w["ana"])

        # Precompute library arrays (off & e180 high_gate) once across ALL full rows
        key_index_all = ref.key_index(fds["keys"])
        e180_mask_all = score.mask_excluded_keys(fds["keys"], excl_keys)
        spec_lib = stage.read_spectra(spec_path, mols)
        per_cand_mm_all = np.where(e180_mask_all, 4, 2).astype(np.int64)
        cut_hg_all = np.where(e180_mask_all, 0.90, 0.70)
        libs_full: dict[str, dict[str, Any]] = {}
        for hk, hide_p in (("noref", fds["hide_noref"]), ("twins", fds["hide_twins"])):
            hidden, _ = stage.read_hide(hide_p, mols, ref)
            l_off, _, _, _ = stage.library_matches(
                ref, fds["mol"], key_index_all, spec_lib, hidden, log=lambda *a: None,
                metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR, min_matched_peaks=2,
            )
            l_hg, _, _, _ = stage.library_matches(
                ref, fds["mol"], key_index_all, spec_lib, hidden, log=lambda *a: None,
                metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR, min_matched_peaks=2,
                per_candidate_min_matched=per_cand_mm_all,
            )
            libs_full[hk] = {"off": l_off, "hg": l_hg, "cut_hg": cut_hg_all}

        spec_r = stage.read_spectra(spec_path, mols, ranker_columns=True)
        regimes = scv2.molecule_regimes_from_spectra(spec_r, n_mol)
        fspec, of_mol, _ = scorers.query_spectra(spec_path, mols)

        # ---- 1. Reproduce Wave D Primary (0.476) on exact t2_cross shortlist & ASSERT <= 0.0002 parity ----
        sl_t2 = fds["short_t2"]
        in_sl_t2 = np.zeros(len(fds["rows"]), dtype=bool)
        in_sl_t2[sl_t2] = True
        raw_frag_v1_t2, raw_loss_v1_t2, _ = scorers.fragments(
            fds["cand_dir"], fds["rows"], fds["mol"], sl_t2, fds["centre_t2"], fds["col"]["formula_key"],
            fspec, of_mol, fds["cfg"].shortlist, fds["cfg"].eps["frag"], processes,
            log=lambda *a: None, water=fds["cfg"].eps.get("frag_water", 0), rules_v2=False,
        )
        raw_frag_v2_t2, _, _ = scorers.fragments(
            fds["cand_dir"], fds["rows"], fds["mol"], sl_t2, fds["centre_t2"], fds["col"]["formula_key"],
            fspec, of_mol, fds["cfg"].shortlist, fds["cfg"].eps["frag"], processes,
            log=lambda *a: None, water=fds["cfg"].eps.get("frag_water", 0), rules_v2=True,
        )
        raw_ana_t2, _ = scorers.analogues(
            fds["cand_dir"], fds["rows"], fds["mol"], sl_t2, fds["centre_t2"], fds["col"]["formula_key"],
            fds["keys_np"], mols, fspec, of_mol, REFERENCE_DIR, fds["hide_noref"], None,
            fds["cfg"].shortlist, fds["cfg"].eps["ana"], processes,
            log=lambda *a: None, form=fds["cfg"].eps.get("ana_form"),
        )
        fla_s0_t2 = f_w * raw_frag_v1_t2 + l_w_raw * raw_loss_v1_t2 + an_w * raw_ana_t2
        fla_s4_t2 = f_w * raw_frag_v2_t2 + an_w * raw_ana_t2

        smis_t2_sl = stage.smiles_of(fds["cand_dir"] / "candidates.parquet", fds["rows"][sl_t2]).astype(str)
        smis_full_dummy = np.full(len(fds["rows"]), "", dtype=object)
        smis_full_dummy[sl_t2] = smis_t2_sl

        if (
            score_store.has_col("glacier", ds, "g3p_glacier_v2_pos_mh")
            and score_store.has_col("glacier", ds, "g3n_glacier_v2_neg_inh")
        ):
            gp_wd = score_store.lookup_rows("glacier", ds, "g3p_glacier_v2_pos_mh", fds["rows"][sl_t2], fds["keys_np"][sl_t2], dtype=np.float64)
            gp_wd_n = score_store.lookup_rows("glacier", ds, "g3p_glacier_v2_pos_mh_n", fds["rows"][sl_t2], fds["keys_np"][sl_t2], dtype=np.int16)
            gn_wd = score_store.lookup_rows("glacier", ds, "g3n_glacier_v2_neg_inh", fds["rows"][sl_t2], fds["keys_np"][sl_t2], dtype=np.float64)
            gn_wd_n = score_store.lookup_rows("glacier", ds, "g3n_glacier_v2_neg_inh_n", fds["rows"][sl_t2], fds["keys_np"][sl_t2], dtype=np.int16)
            g2_wd_full = np.full(len(fds["rows"]), np.nan, dtype=np.float64)
            g2_wd_full[sl_t2] = IV3.compose_glacier_pos_neg(gp_wd, gp_wd_n, gn_wd, gn_wd_n)
        else:
            g2_wd_full = CV2._compute_external_glacier_scores(
                "glacier_v2_hybrid", np.full(len(fds["rows"]), np.nan), spec_path, mols, fds["mol"], in_sl_t2,
                smis_full_dummy, {}, wd_locked.get("glacier_pos_sha256"), wd_locked.get("glacier_neg_sha256"),
                processes=processes,
            )
        fl_v2_wd_cached = None
        if (
            str(wd_comb_cfg["flare_v2_adduct_weights"]) == "formate_equal"
            and score_store.has_col("flare", ds, "flare_flare_v2_ema_score_fe")
        ):
            cm_v2 = score_store.get_flare_col_meta(ds, "flare_flare_v2_ema_score_fe")
            if cm_v2 is not None and not bool(cm_v2.get("strip_stereo", False)):
                fl_v2_wd_cached = score_store.lookup_rows(
                    "flare", ds, "flare_flare_v2_ema_score_fe", fds["rows"][sl_t2], fds["keys_np"][sl_t2], dtype=np.float64
                )
        if fl_v2_wd_cached is not None:
            fl_wd_v1 = score_shortlist_multi(
                [Path(wd_locked["flare_v1_checkpoint"])],
                fds["mol"], sl_t2, smis_t2_sl.tolist(), spec_r, n_mol,
                adduct_weights_tables=[str(wd_comb_cfg["flare_v1_adduct_weights"])],
                pooling="weighted-mean", device="cpu", threads=threads, processes=processes, log=log,
            )
            fl_wd_res = (fl_wd_v1[0], {"flare_score": fl_v2_wd_cached})
        else:
            fl_wd_res = score_shortlist_multi(
                [Path(wd_locked["flare_v1_checkpoint"]), Path(wd_locked["flare_v2_checkpoint"])],
                fds["mol"], sl_t2, smis_t2_sl.tolist(), spec_r, n_mol,
                adduct_weights_tables=[str(wd_comb_cfg["flare_v1_adduct_weights"]), str(wd_comb_cfg["flare_v2_adduct_weights"])],
                pooling="weighted-mean", device="cpu", threads=threads, processes=processes, log=log,
            )
        ice_sim_store = INPUTS / "iceberg_timstof" / "simulations"
        ice_sims = [ice_sim_store] if ice_sim_store.is_dir() else None
        ice_cache = OUT / "v3_eval" / "iceberg_ext_cache"
        ice_wd_sl, _ = ice_scorer.score_shortlist(
            Path(wd_locked["iceberg_checkpoint"]), spec_path, mols, fds["mol"], sl_t2, smis_t2_sl.tolist(),
            mode="backfill", glacier_scores=g2_wd_full,
            instrument=str(wd_locked["iceberg_instrument"]), metric=str(wd_locked["iceberg_metric"]),
            entropy_weight=float(wd_locked["iceberg_entropy_weight"]), energy_match=bool(wd_locked["iceberg_energy_match"]),
            null_energy=str(wd_locked["iceberg_null_energy"]), max_nodes=int(wd_locked["iceberg_max_nodes"]),
            simulations=ice_sims, cache=ice_cache,
            device="cpu", threads=threads, processes=processes, log=log,
        )

        e4_parts = [fds["legacy_cos"]["fe"][t] for t in ("A_ema", "B_ema", "sim67", "final30B")]
        e4_mean_full = np.nan_to_num(np.mean(np.stack([np.nan_to_num(p, nan=0.0) for p in e4_parts]), axis=0), nan=0.0)
        anchor_wd = CV2.compute_mean_anchor_spectral(e4_mean_full[sl_t2], g2_wd_full[sl_t2], None, b_w=b_w, c_w=c_w)
        sp_wd, _ = scv2.apply_combiner(
            wd_comb_cfg, fds["mol"], sl_t2, n_mol,
            {"ranker": e4_mean_full[sl_t2], "glacier": g2_wd_full[sl_t2], "flare_v1": fl_wd_res[0]["flare_score"], "flare_v2": fl_wd_res[1]["flare_score"], "iceberg": ice_wd_sl},
            anchor_wd, regimes,
        )
        tot_wd = fds["prior"] + a_w * fds["fllr_v1"] + b_w * e4_mean_full
        tot_wd[sl_t2] = fds["prior"][sl_t2] + a_w * fds["fllr_v1"][sl_t2] + fla_s0_t2[sl_t2] + sp_wd

        eval_wd = {
            "nolib": S4E.rank_with_cutoff(fds["mol"], mols, tot_wd, fds["col"]["formula_rank"], fds["is_ans"], pop_index, lib_v=None),
            "noref": S4E.rank_with_cutoff(fds["mol"], mols, tot_wd, fds["col"]["formula_rank"], fds["is_ans"], pop_index, lib_v=libs_full["noref"]["off"], cutoff=0.70),
            "twins": S4E.rank_with_cutoff(fds["mol"], mols, tot_wd, fds["col"]["formula_rank"], fds["is_ans"], pop_index, lib_v=libs_full["twins"]["off"], cutoff=0.70),
        }
        ref_ds = ref_ext["datasets"][ds]["comparisons"]
        parity_checks: dict[str, Any] = {}
        for cond in ("nolib", "noref", "twins"):
            parity_checks[cond] = {}
            for check_sn in [k for k in ("all", "unseen_all", "key172", "pubchem_201") if k in slices]:
                got_v = round(float(eval_wd[cond][1].reindex(slices[check_sn]).mean()), 4)
                want_v = float(ref_ds[cond]["vs_W1_t2"][check_sn]["variant"])
                diff_v = abs(got_v - want_v)
                parity_checks[cond][check_sn] = {"got": got_v, "want": want_v, "abs_diff": round(diff_v, 6)}
                if diff_v > WAVE_D_PARITY_TOL:
                    raise AssertionError(
                        f"Wave D Primary (0.476) reproduction mismatch on {ds} {cond} {check_sn}: "
                        f"got={got_v}, want={want_v} (tol={WAVE_D_PARITY_TOL})"
                    )
        log(f"  [{ds}] VERIFIED Wave D Primary (0.476) exact parity (<= {WAVE_D_PARITY_TOL}) across all key slices & conditions!")

        # Helper: resolve GLACIER + FLARE + ICEBERG channels on any shortlist `sl_idx` for arrangement `arr`
        def _score_arr_on_shortlist(
            arr: dict[str, Any],
            rk_full: np.ndarray,
            without_cos: np.ndarray,
            sl_idx: np.ndarray,
            fla_full: np.ndarray,
        ) -> tuple[dict[str, tuple[pd.Series, pd.Series]], dict[str, Any]]:
            comb_cfg = arr_comb_cfgs[arr["id"]]
            with_s4 = bool(arr.get("with_s4", True))
            fllr = fds["fllr_f3"] if with_s4 else fds["fllr_v1"]
            sl_orig = fds["rows"][sl_idx]
            sl_keys = fds["keys_np"][sl_idx]
            sl_smis = stage.smiles_of(fds["cand_dir"] / "candidates.parquet", sl_orig).astype(str)

            # GLACIER: unified store-first + live cache-miss simulate_missing_multi fallback (v3, v2, or mixed)
            gl_sl = resolve_glacier_channel_on_shortlist(
                arr["glacier"], ds, spec_path, mols, fds["mol"][sl_idx],
                sl_orig, sl_keys, sl_smis, score_store, processes=processes, threads=threads,
            )

            # FLARE slots (production deployable: EXACTLY 1 checkpoint per slot; respects strip_stereo & instrument_override)
            fl_spec = arr["flare"]
            rk_base = np.where(without_cos[fds["mol"]], 0.0, rk_full)
            ch_vals: dict[str, np.ndarray] = {"ranker": rk_full[sl_idx], "glacier": gl_sl}
            for slot_name, slot_info in fl_spec["slots"].items():
                ch_vals[slot_name] = resolve_flare_slot_scores(
                    str(arr["id"]), slot_name, slot_info, fl_spec, ds,
                    fds["mol"], sl_idx, sl_orig, sl_keys, sl_smis, spec_r, n_mol,
                    score_store, threads=threads, processes=processes, log_fn=log,
                )

            # ICEBERG backfill (strictly respects arr["iceberg_backfill"] and combiner config; fails closed if spec missing)
            ice_sl = _resolve_arrangement_iceberg_backfill(
                arr, comb_cfg, spec_path, mols, fds["mol"], sl_idx, sl_smis, gl_sl,
                len(fds["rows"]), threads=threads, processes=processes,
                simulations=ice_sims, cache=ice_cache, log=log,
            )
            if ice_sl is not None:
                ch_vals["iceberg"] = ice_sl

            anchor = CV2.compute_mean_anchor_spectral(rk_base[sl_idx], gl_sl, None, b_w=b_w, c_w=c_w)
            new_sp, st_comb = scv2.apply_combiner(
                comb_cfg, fds["mol"], sl_idx, n_mol, ch_vals, anchor, regimes, without_cosine=without_cos,
            )
            tot = fds["prior"] + a_w * fllr + b_w * rk_base
            tot[sl_idx] = fds["prior"][sl_idx] + a_w * fllr[sl_idx] + fla_full[sl_idx] + new_sp

            ev = {
                "nolib": S4E.rank_with_cutoff(fds["mol"], mols, tot, fds["col"]["formula_rank"], fds["is_ans"], pop_index, lib_v=None),
                "noref": S4E.rank_with_cutoff(
                    fds["mol"], mols, tot, fds["col"]["formula_rank"], fds["is_ans"], pop_index,
                    lib_v=libs_full["noref"]["hg" if with_s4 else "off"],
                    cutoff=libs_full["noref"]["cut_hg"] if with_s4 else 0.70,
                ),
                "twins": S4E.rank_with_cutoff(
                    fds["mol"], mols, tot, fds["col"]["formula_rank"], fds["is_ans"], pop_index,
                    lib_v=libs_full["twins"]["hg" if with_s4 else "off"],
                    cutoff=libs_full["twins"]["cut_hg"] if with_s4 else 0.70,
                ),
            }
            return ev, st_comb

        def _compare_vs_wd(ev_v):
            return {
                cond: {
                    sn: S4E.paired_stats(
                        eval_wd[cond][1].reindex(sidx).to_numpy(float),
                        ev_v[cond][1].reindex(sidx).to_numpy(float),
                        eval_wd[cond][0].reindex(sidx).to_numpy(float),
                        ev_v[cond][0].reindex(sidx).to_numpy(float),
                        rng,
                    )
                    for sn, sidx in slices.items()
                }
                for cond in ("nolib", "noref", "twins")
            }

        # Baseline Wave D shortlist K=100 recall set (for live shortlist recall comparison)
        wd_hits_m = {mols[mi] for mi in np.flatnonzero(np.bincount(fds["mol"][in_sl_t2 & fds["is_ans"]], minlength=n_mol) > 0).tolist()}

        arr_reports: dict[str, Any] = {}
        for arr in locked["arrangements"]:
            aid = arr["id"]
            with_s4 = bool(arr.get("with_s4", True))
            log(f"  [{ds}] Evaluating locked arrangement {aid!r} (with_s4={with_s4})...")
            rk_full, without_cos = _resolve_arrangement_ranker_full(
                arr, fds, score_store, live_cpu_cache=live_cpu_cache, processes=processes, threads=threads,
            )

            # (a) Cached Wave D shortlist comparison (apples-to-apples reranking delta)
            ev_cached, st_cached = _score_arr_on_shortlist(
                arr, rk_full, without_cos, sl_t2, fla_s4_t2 if with_s4 else fla_s0_t2,
            )
            cmp_cached = _compare_vs_wd(ev_cached)

            entry_rep: dict[str, Any] = {
                "cached_shortlist_stats": st_cached,
                "cached_shortlist_vs_wave_d": cmp_cached,
            }

            # (b) LIVE end-to-end shortlist selection on full candidates.parquet
            if eval_live_shortlist:
                sl_live, centre_live = _build_arrangement_live_shortlist(arr, fds, rk_full, without_cos)
                in_sl_live = np.zeros(len(fds["rows"]), dtype=bool)
                in_sl_live[sl_live] = True
                live_hits_m = {mols[mi] for mi in np.flatnonzero(np.bincount(fds["mol"][in_sl_live & fds["is_ans"]], minlength=n_mol) > 0).tolist()}
                live_recall_slices = {}
                for sn, sidx in slices.items():
                    ms = set(sidx)
                    n_s = len(ms)
                    b_h, v_h = len(wd_hits_m & ms), len(live_hits_m & ms)
                    live_recall_slices[sn] = {
                        "n": n_s,
                        "wave_d_recall": round(b_h / max(n_s, 1), 4),
                        "live_recall": round(v_h / max(n_s, 1), 4),
                        "diff": round((v_h - b_h) / max(n_s, 1), 4),
                        "rescued": len((live_hits_m - wd_hits_m) & ms),
                        "dropped": len((wd_hits_m - live_hits_m) & ms),
                    }

                rf_live, rl_live, _ = scorers.fragments(
                    fds["cand_dir"], fds["rows"], fds["mol"], sl_live, centre_live, fds["col"]["formula_key"],
                    fspec, of_mol, fds["cfg"].shortlist, fds["cfg"].eps["frag"], processes,
                    log=lambda *a: None, water=fds["cfg"].eps.get("frag_water", 0), rules_v2=with_s4,
                )
                ra_live, _ = scorers.analogues(
                    fds["cand_dir"], fds["rows"], fds["mol"], sl_live, centre_live, fds["col"]["formula_key"],
                    fds["keys_np"], mols, fspec, of_mol, REFERENCE_DIR, fds["hide_noref"], None,
                    fds["cfg"].shortlist, fds["cfg"].eps["ana"], processes,
                    log=lambda *a: None, form=fds["cfg"].eps.get("ana_form"),
                )
                fla_live = (f_w * rf_live + an_w * ra_live) if with_s4 else (f_w * rf_live + l_w_raw * rl_live + an_w * ra_live)
                ev_live, st_live = _score_arr_on_shortlist(arr, rk_full, without_cos, sl_live, fla_live)
                cmp_live = _compare_vs_wd(ev_live)
                entry_rep["live_shortlist_recall_vs_wave_d"] = live_recall_slices
                entry_rep["live_end_to_end_stats"] = st_live
                entry_rep["live_end_to_end_vs_wave_d"] = cmp_live

            arr_reports[aid] = entry_rep
            # Log prominent summary lines
            for mode_lbl, cmp_d in (("CACHED", cmp_cached), *( [("LIVE", entry_rep["live_end_to_end_vs_wave_d"])] if eval_live_shortlist else [] )):
                show_k = [k for k in ("key172", "pubchem_201", "unseen_noref_373", "unseen_non_mh", "all") if k in cmp_d["noref"]]
                txt = " | ".join(
                    f"{k}={cmp_d['noref'][k]['base']:.4f}->{cmp_d['noref'][k]['variant']:.4f}({cmp_d['noref'][k]['diff']:+.4f} [{cmp_d['noref'][k]['ci95'][0]:+.4f},{cmp_d['noref'][k]['ci95'][1]:+.4f}])"
                    for k in show_k
                )
                log(f"    [{ds} {aid} {mode_lbl:6s} noref] {txt}")

            if ds == "casmi2022_transfer" and "key172" in cmp_cached["noref"]:
                report["forecast_row_summary"][aid] = {
                    "row_name": "never seen, no reference spectrum left, annotated answer (CASMI 2022 transfer, n=172)",
                    "cached_noref_key172": cmp_cached["noref"]["key172"],
                    "cached_nolib_key172": cmp_cached["nolib"]["key172"],
                    **(
                        {
                            "live_noref_key172": entry_rep["live_end_to_end_vs_wave_d"]["noref"]["key172"],
                            "live_nolib_key172": entry_rep["live_end_to_end_vs_wave_d"]["nolib"]["key172"],
                        }
                        if eval_live_shortlist
                        else {}
                    ),
                }

        report["datasets"][ds] = {
            "slice_counts": {k: int(len(v)) for k, v in slices.items()},
            "wave_d_parity_verification": parity_checks,
            "arrangements": arr_reports,
        }

    report["total_seconds"] = round(time.monotonic() - t0, 1)
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    log(f"LOCKED EXTERNAL EVALUATION COMPLETE in {report['total_seconds']}s -> {out_json}")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="STRICTLY LOCKED ONE-SHOT External CASMI Evaluation Harness for Track v3")
    ap.add_argument("--external", action="store_true", help="REQUIRED explicit unlock for one-shot external CASMI read")
    ap.add_argument("--dev-locked", required=False, default=None, help="REQUIRED SHA-256-sealed dev_locked_v3.json")
    ap.add_argument("--prepare-external-bundle", action="store_true", help="Prepare CASMI bundle for fast Colab L4 inference")
    ap.add_argument("--bundle-stage", default="shortlist", choices=("ranker", "shortlist", "cached"))
    ap.add_argument("--bundle-out", default=str(OUT / "v3_eval" / "external_bundle"))
    ap.add_argument("--ranker-scores-dir", action="append", default=[], help="Optional full-candidate external ranker scores dir for --bundle-stage shortlist")
    ap.add_argument("--external-scores-dir", action="append", default=[], help="Directory containing returned external v3 score parquets (repeatable)")
    ap.add_argument("--cached-only", action="store_true", help="Skip live end-to-end shortlist evaluation (cached Wave-D shortlist only)")
    ap.add_argument("--out-json", default=str(ROOT / "pipeline" / "results" / "v3_eval" / "v3_external_locked.json"))
    ap.add_argument("--processes", type=int, default=12)
    ap.add_argument("--threads", type=int, default=16)
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    locked = enforce_locked_external_gate(bool(args.external), args.dev_locked)
    if args.prepare_external_bundle:
        prepare_external_bundle(
            locked,
            Path(args.bundle_out),
            stage_kind=args.bundle_stage,
            ranker_scores_dirs=[Path(p) for p in args.ranker_scores_dir] if args.ranker_scores_dir else None,
            processes=int(args.processes),
            threads=int(args.threads),
        )
        return
    if not args.external_scores_dir:
        raise SystemExit("Must pass at least one --external-scores-dir (or --prepare-external-bundle)")
    run_locked_external_evaluation(
        locked,
        Path(args.dev_locked),
        external_scores_dirs=[Path(p) for p in args.external_scores_dir],
        out_json=Path(args.out_json),
        eval_live_shortlist=not bool(args.cached_only),
        processes=int(args.processes),
        threads=int(args.threads),
    )


if __name__ == "__main__":
    main()
