"""Unit and end-to-end tests for W9-E Track 2 reach & formula hygiene (#51a, #51b, #52)."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clean.adducts import ELECTRON, PROTON
import pipeline.config as CFG
from pipeline.formula import elements, rules
from pipeline.formula_to_isomer import index as idx_mod
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import combiner
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank.fusion import MOLECULE_SCHEMA, RANKED_SCHEMA
from pipeline.isomer_rank.reference import Reference

KAGGLE_UPLOAD_PATH = ROOT / "pipeline" / "deploy" / "kaggle_upload.py"


def _load(rel: str, name: str):
    p = ROOT / rel
    spec = importlib.util.spec_from_file_location(name, p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_mini_index(tmp_path: Path, entries: list[dict[str, Any]]) -> Index:
    """Build a valid minimal `Index` on disk from a list of `{smiles, in_library, in_coconut}` dicts."""
    rows = []
    for e in entries:
        smi = str(e["smiles"])
        filed = structures.neutral_form(smi)
        assert filed.drop is None, f"unfilable test SMILES {smi}: {filed}"
        ck = str(e.get("key") or structures.competition_key(smi))
        rows.append({
            "formula_key": int(filed.formula_key),
            "key": ck,
            "smiles": filed.smiles,
            "in_library": bool(e.get("in_library", True)),
            "in_coconut": bool(e.get("in_coconut", True)),
            "in_taxonomy": bool(e.get("in_taxonomy", False)),
            "in_hmdb": False,
            "in_massbank": False,
            "in_drug": False,
            "in_patent": False,
            "in_norman": False,
            "n_taxa": 1 if e.get("in_coconut", True) else 0,
            "pmid_count": 0,
            "patent_count": 0,
        })
    rows.sort(key=lambda r: (r["formula_key"], r["key"]))
    fks = np.array([r["formula_key"] for r in rows], dtype=np.uint64)
    uniq, first_idx = np.unique(fks, return_index=True)
    starts = np.r_[first_idx, len(rows)].astype(np.int64)

    idir = tmp_path / "mini_index"
    idir.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=idx_mod.SCHEMA)
    with ipc.new_file(str(idir / idx_mod.INDEX_FILE), idx_mod.SCHEMA) as w:
        w.write_table(table)
    np.save(idir / idx_mod.KEYS_FILE, uniq)
    np.save(idir / idx_mod.STARTS_FILE, starts)
    rec = {"versions": {"key_layout": rules.KEY_LAYOUT}}
    (idir / idx_mod.RECORD_FILE).write_text(json.dumps(rec), encoding="utf-8")
    return Index(idir)


class _MiniReference(Reference):
    """Lightweight `Reference` subclass for fast deterministic unit & end-to-end tests."""

    def __init__(self, spectra_rows: list[dict[str, Any]]):
        # Group by (key, adduct) in canonical order
        key_list = sorted({str(r["key"]) for r in spectra_rows})
        self.keys = np.array([k.encode("ascii") for k in key_list], dtype="S14")
        self._key_to_idx = {k: i for i, k in enumerate(key_list)}
        adducts = sorted({str(r["adduct"]) for r in spectra_rows})
        self.adduct_code = {a: i for i, a in enumerate(adducts)}

        ordered = sorted(spectra_rows, key=lambda r: (self._key_to_idx[str(r["key"])], self.adduct_code[str(r["adduct"])]))
        self.n = len(ordered)
        self.spectrum_key = np.array([self._key_to_idx[str(r["key"])] for r in ordered], dtype=np.int64)
        self.spectrum_adduct = np.array([self.adduct_code[str(r["adduct"])] for r in ordered], dtype=np.int64)
        self.spectrum_precursor_mz = np.array([float(r["precursor_mz"]) for r in ordered], dtype=np.float64)

        mzs, its, starts = [], [], [0]
        for r in ordered:
            m = np.asarray(r["mz"], dtype=np.float64)
            it = np.asarray(r["it"], dtype=np.float64)
            o = np.argsort(m)
            mzs.append(m[o])
            its.append(it[o])
            starts.append(starts[-1] + len(m))
        self.peak_mz = np.concatenate(mzs) if mzs else np.zeros(0, dtype=np.float64)
        self.peak_intensity = np.concatenate(its) if its else np.zeros(0, dtype=np.float64)
        self.spectrum_peak_starts = np.array(starts, dtype=np.int64)

        self._spans: dict[tuple[int, int], tuple[int, int]] = {}
        for i, (ki, ai) in enumerate(zip(self.spectrum_key.tolist(), self.spectrum_adduct.tolist())):
            if (ki, ai) not in self._spans:
                self._spans[(ki, ai)] = (i, i + 1)
            else:
                self._spans[(ki, ai)] = (self._spans[(ki, ai)][0], i + 1)

    def key_index(self, col) -> np.ndarray:
        vals = col.to_pylist() if hasattr(col, "to_pylist") else list(col)
        return np.array([self._key_to_idx.get(str(v), -1) for v in vals], dtype=np.int64)

    def groups(self, kidx: np.ndarray, acode: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        st = np.zeros(len(kidx), dtype=np.int64)
        en = np.zeros(len(kidx), dtype=np.int64)
        for i, (k, a) in enumerate(zip(kidx.tolist(), acode.tolist())):
            s, e = self._spans.get((int(k), int(a)), (0, 0))
            st[i], en[i] = s, e
        return st, en


# ---------------------------------------------------------------------------
# (i) Config, Profile, Notebook Round-Trip & Default-OFF Parity
# ---------------------------------------------------------------------------

def test_hygiene_config_defaults_and_profile_parity() -> None:
    p12 = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c_reach_v3_p12").to_stage_kwargs(include_defaults=True)
    hyg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c_reach_v3_p12_hygiene").to_stage_kwargs(include_defaults=True)
    diff = {k for k in set(p12) | set(hyg) if CFG.value_changed(p12.get(k), hyg.get(k))}
    assert diff == {"reach_exclude_e180_parents", "reach_novel_formula_rescue"}
    assert p12["reach_exclude_e180_parents"] is False
    assert p12["reach_novel_formula_rescue"] is False
    assert hyg["reach_exclude_e180_parents"] is True
    assert hyg["reach_novel_formula_rescue"] is True
    assert hyg["reach_novel_formula_min_mass"] == 400.0
    assert hyg["reach_novel_formula_min_modcos"] == 0.65
    assert hyg["reach_novel_formula_max_formulas"] == 2

    # Round-trip through Kaggle notebook source
    ku = _load("pipeline/deploy/kaggle_upload.py", "_test_w9e_ku")
    kcfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c_reach_v3_p12_hygiene", kaggle_mode=True)
    src = ku.notebook_source(kcfg.weights, stack_options=kcfg.to_stack_options())
    assert "REACH_EXCLUDE_E180_PARENTS = True" in src
    assert "REACH_NOVEL_FORMULA_RESCUE = True" in src
    ns: dict[str, Any] = {}
    exec(compile(src, "<hygiene_profile>", "exec"), ns)
    out = ns["stack_options"](one_fn=lambda n: Path("/fake_kaggle_input") / n, copy_fn=lambda s, t: Path("/fake_tmp") / t / s.name)
    assert out["reach_exclude_e180_parents"] is True
    assert out["reach_novel_formula_rescue"] is True


@pytest.mark.parametrize(
    ("sets", "msg"),
    [
        ({"reach_exclude_e180_parents": True}, "require --deep-reach"),
        ({"reach_novel_formula_rescue": True}, "require --deep-reach"),
        ({"deep_reach": True, "reach_novel_formula_min_mass": 500.0}, "require --reach-novel-formula-rescue"),
        ({"deep_reach": True, "reach_novel_formula_min_modcos": 0.70}, "require --reach-novel-formula-rescue"),
        ({"deep_reach": True, "reach_novel_formula_max_formulas": 1}, "require --reach-novel-formula-rescue"),
    ],
)
def test_hygiene_config_validation(sets: dict[str, Any], msg: str) -> None:
    with pytest.raises(ValueError, match=msg):
        CFG.PipelineConfig.from_dict(sets)


# ---------------------------------------------------------------------------
# (ii) #51a RefParentIndex exclude_keys shrinks index & prevents e180 cap consumption
# ---------------------------------------------------------------------------

def test_51a_exclude_keys_prevents_e180_cap_consumption(tmp_path: Path) -> None:
    # Two same-formula parents (C15H10O6 = kaempferol / luteolin): one synthetic e180, one real NP.
    smi_e180 = "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"  # kaempferol
    smi_real = "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"  # luteolin
    k_e180 = structures.competition_key(smi_e180)
    k_real = structures.competition_key(smi_real)
    assert k_e180 and k_real and k_e180 != k_real

    # Target formula = parent + CH2 (C16H12O6)
    f_parent = rules.unpack_keys([structures.neutral_form(smi_real).formula_key])[0]
    f_target = f_parent.copy()
    f_target[rules.INDEX["C"]] += 1
    f_target[rules.INDEX["H"]] += 2
    fk_target = int(rules.pack_keys(f_target)[0])
    dmz_ch2 = float(rules.MASSES[rules.INDEX["C"]] + 2 * rules.MASSES[rules.INDEX["H"]])

    idx = _make_mini_index(tmp_path, [
        {"smiles": smi_e180, "key": k_e180, "in_library": True, "in_coconut": False},
        {"smiles": smi_real, "key": k_real, "in_library": True, "in_coconut": True},
    ])
    m_par = float(rules.mass_of(f_parent)[0]) + PROTON
    ref = _MiniReference([
        # e180 has slightly higher cosine (exact 3 peaks) than real (2 of 3 peaks)
        {"key": k_e180, "adduct": "[M+H]+", "precursor_mz": m_par, "mz": [121.0, 153.0, 229.0], "it": [0.5, 0.8, 1.0]},
        {"key": k_real, "adduct": "[M+H]+", "precursor_mz": m_par, "mz": [121.0, 153.0, 211.0], "it": [0.5, 0.8, 1.0]},
    ])

    q_spec = {
        "mol": np.array([0], dtype=np.int64),
        "adduct": ["[M+H]+"],
        "precursor_mz": np.array([m_par + dmz_ch2], dtype=np.float64),
        "mz": np.array([121.0, 153.0, 229.0 + dmz_ch2], dtype=np.float64),
        "it": np.array([0.5, 0.8, 1.0], dtype=np.float64),
        "off": np.array([0, 3], dtype=np.int64),
    }

    pidx_full = VNG.RefParentIndex(idx, ref, np_only=False)
    assert pidx_full.n_parents == 2 and pidx_full.n_excluded_keys == 0
    par_full, _ = VNG.find_grounded_parents(["q1"], {"q1": [fk_target]}, q_spec, ref, pidx_full, max_parents_per_mol=1, min_modcos=0.25)
    assert len(par_full["q1"]) == 1 and par_full["q1"][0]["parent_key"] == k_e180

    pidx_clean = VNG.RefParentIndex(idx, ref, np_only=False, exclude_keys={k_e180})
    assert pidx_clean.n_parents == 1 and pidx_clean.n_excluded_keys == 1
    par_clean, _ = VNG.find_grounded_parents(["q1"], {"q1": [fk_target]}, q_spec, ref, pidx_clean, max_parents_per_mol=1, min_modcos=0.25)
    assert len(par_clean["q1"]) == 1 and par_clean["q1"][0]["parent_key"] == k_real


# ---------------------------------------------------------------------------
# (iii)-(vi) #51b Novel-Formula Rescue: Empty Shortlist, novel_llr > known,
#            Condition A Zero-Trigger, and Leak Guards
# ---------------------------------------------------------------------------

def _build_51b_fixture(tmp_path: Path):
    """Build a >400 Da flavone-glycoside parent (C21H20O10, ~432 Da) and a methylated novel
    query (C22H22O10, ~446 Da, absent from index.arrow)."""
    # Apigenin 7-O-glucoside (C21H20O10, exact neutral mass 432.1056 Da > 400 Da)
    par_smi = "O=c1cc(-c2ccc(O)cc2)oc2cc(OC3OC(CO)C(O)C(O)C3O)cc(O)c12"
    par_key = structures.competition_key(par_smi)
    par_filed = structures.neutral_form(par_smi)
    assert par_key and par_filed.drop is None
    par_counts = rules.unpack_keys([par_filed.formula_key])[0]
    par_mass = float(rules.mass_of(par_counts)[0])
    assert par_mass > 400.0

    # Novel target = parent + CH2 (O-methylation -> C22H22O10, ~446.1213 Da, NOT in mini index)
    tgt_counts = par_counts.copy()
    tgt_counts[rules.INDEX["C"]] += 1
    tgt_counts[rules.INDEX["H"]] += 2
    tgt_fk = int(rules.pack_keys(tgt_counts)[0])
    tgt_mass = float(rules.mass_of(tgt_counts)[0])
    dmz = tgt_mass - par_mass

    idx = _make_mini_index(tmp_path, [
        {"smiles": par_smi, "key": par_key, "in_library": True, "in_coconut": True},
    ])
    # Realistic fragment ions of C21H20O10 (e.g. apigenin aglycone m/z 271.0601 = [C15H10O5+H]+,
    # C7H5O4+ = 153.0182, C8H7O2+ = 119.0491) shifted by dmz on aglycone
    par_mzs = [119.0491, 153.0182, 271.0601]
    par_its = [0.3, 0.5, 1.0]
    q_mzs = [119.0491, 153.0182, 271.0601 + dmz]
    q_its = [0.3, 0.5, 1.0]

    ref = _MiniReference([
        {"key": par_key, "adduct": "[M+H]+", "precursor_mz": par_mass + PROTON, "mz": par_mzs, "it": par_its},
    ])

    spec_p = tmp_path / "spectra.parquet"
    pq.write_table(
        pa.table({
            "molecule_id": ["q_novel"],
            "adduct": ["[M+H]+"],
            "precursor_mz": [tgt_mass + PROTON],
            "ms2_mzs": [q_mzs],
            "ms2_normalized_intensities": [q_its],
            "instrument_type": ["QTOF"],
        }),
        spec_p,
    )
    flat_spec = {
        "mol": np.array([0], dtype=np.int64),
        "adduct": ["[M+H]+"],
        "precursor_mz": np.array([tgt_mass + PROTON], dtype=np.float64),
        "mz": np.array(q_mzs, dtype=np.float64),
        "it": np.array(q_its, dtype=np.float64),
        "off": np.array([0, len(q_mzs)], dtype=np.int64),
    }
    return idx, ref, spec_p, flat_spec, par_key, tgt_fk, tgt_mass


def test_51b_empty_shortlist_end_to_end_and_zero_nans(tmp_path: Path) -> None:
    idx, ref, spec_p, flat_spec, par_key, tgt_fk, _ = _build_51b_fixture(tmp_path)

    # Empty ranked & empty candidate arrays (n_known_formulas == 0!)
    empty_ranked = pa.Table.from_pylist([], schema=RANKED_SCHEMA)
    mt = pa.Table.from_pylist(
        [{"molecule_id": "q_novel", "status": "no_candidates", "n_candidates": 0, "n_guesses": 0, "n_spectra": 1, "seconds": 0.0}],
        schema=MOLECULE_SCHEMA,
    )
    col = {
        "formula_key": np.zeros(0, dtype=np.uint64),
        "formula_rank": np.zeros(0, dtype=np.int64),
    }

    def _fake_scorer(virt_rows, rk_stats=None, comb_offsets=None):
        n = len(virt_rows)
        return np.linspace(5.0, 2.0, n, dtype=np.float64), np.full(n, 0.75, dtype=np.float64)

    new_ranked, new_mt, tel = DRS.apply_deep_reach_post_stage(
        ranked=empty_ranked,
        mt=mt,
        molecules=["q_novel"],
        mol=np.zeros(0, dtype=np.int64),
        keys=pa.array([], type=pa.string()),
        col=col,
        kept=np.zeros(0, dtype=np.int64),
        s={"formula": np.zeros(0, dtype=np.float64), "spectral": np.zeros(0, dtype=np.float64)},
        term=np.zeros(0, dtype=np.float64),
        short=None,
        spec=flat_spec,
        spectra_path=spec_p,
        c_record={},
        cfg=None,
        opts={
            "deep_reach": True,
            "deep_reach_stage1_mode": "ens4",
            "deep_reach_vnp1_cap": 6,
            "deep_reach_vnp2_cap": 0,
            "deep_reach_regio_cap": 0,
            "reach_novel_formula_rescue": True,
            "reach_novel_formula_min_mass": 400.0,
            "reach_novel_formula_min_modcos": 0.65,
            "reach_novel_formula_max_formulas": 2,
            "ppm": 15.0,
        },
        reference=ref,
        mode_hide=None,
        ranker=None,
        glacier=None,
        combiner_v2_cfg=None,
        cv2_new_sp_short=None,
        per_ckpt_cos=None,
        raw_ranker_cos_before_flare=None,
        raw_glacier_before_iceberg=None,
        raw_fl_v1_short=None,
        raw_fl_v2_short=None,
        raw_ice_short=None,
        eff_neg_null_energy="35ev",
        keep=25,
        processes=1,
        index_path=idx.path,
        virtual_scorer_fn=_fake_scorer,
        log=lambda _m: None,
    )

    assert tel["n_novel_formula_mols"] == 1
    assert tel["n_novel_formulas_proposed"] >= 1
    assert tel["n_empty_shortlist_admitted"] == 1
    assert new_ranked.num_rows >= 1
    # Every emitted candidate has exact novel formula, zero prior, finite scores (zero NaNs)
    fks = new_ranked.column("formula_key").to_pylist()
    assert tgt_fk in fks
    assert all(float(x) == 0.0 for x in new_ranked.column("prior").to_pylist())
    assert all(math.isfinite(float(x)) for x in new_ranked.column("score").to_pylist())
    assert all(math.isfinite(float(x)) for x in new_ranked.column("spectral").to_pylist())
    assert all(math.isfinite(float(x)) for x in new_ranked.column("formula").to_pylist())
    assert new_ranked.column("rank").to_pylist()[0] == 1
    mt_row = new_mt.to_pylist()[0]
    assert mt_row["status"] == "ranked" and mt_row["n_guesses"] == new_ranked.num_rows


def test_51b_zero_harm_gate_and_leak_guards(tmp_path: Path) -> None:
    idx, ref, spec_p, flat_spec, par_key, tgt_fk, _ = _build_51b_fixture(tmp_path)
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    opts = {
        "reach_novel_formula_rescue": True,
        "reach_novel_formula_min_mass": 400.0,
        "reach_novel_formula_min_modcos": 0.65,
        "reach_novel_formula_max_formulas": 2,
        "ppm": 15.0,
    }

    # Case A: novel_llr > best_known_llr (-100.0) -> triggers and appends tgt_fk with distinct formula_rank (W3)
    top_f_a: dict[str, list[int]] = {"q_novel": [12345]}
    fk_map_a: dict[tuple[str, int], tuple[float, int]] = {("q_novel", 12345): (-100.0, 1)}
    nm_a, nf_a = DRS._apply_novel_formula_rescue(
        ["q_novel"], top_f_a, fk_map_a, {"q_novel": -100.0},
        spec_p, flat_spec, ref, pidx, idx, opts=opts, hidden=None, excluded_parent_keys_by_mol=None,
    )
    assert nm_a == 1 and nf_a >= 1 and tgt_fk in top_f_a["q_novel"]
    assert fk_map_a[("q_novel", tgt_fk)][1] == 2  # distinct from known formula_rank=1 (W3)

    # Case B: Condition A zero-trigger when best_known_llr (+100.0) >= novel_llr -> 0 triggers!
    top_f_b: dict[str, list[int]] = {"q_novel": [12345]}
    fk_map_b: dict[tuple[str, int], tuple[float, int]] = {("q_novel", 12345): (100.0, 1)}
    nm_b, nf_b = DRS._apply_novel_formula_rescue(
        ["q_novel"], top_f_b, fk_map_b, {"q_novel": 100.0},
        spec_p, flat_spec, ref, pidx, idx, opts=opts, hidden=None, excluded_parent_keys_by_mol=None,
    )
    assert nm_b == 0 and nf_b == 0 and top_f_b["q_novel"] == [12345]

    # Case C: Leak guard — hidden spectrum (mol_idx=0 * ref.n + ref_spec_idx=0) blocks proposal
    top_f_h: dict[str, list[int]] = {"q_novel": []}
    nm_h, nf_h = DRS._apply_novel_formula_rescue(
        ["q_novel"], top_f_h, {}, {},
        spec_p, flat_spec, ref, pidx, idx, opts=opts,
        hidden=np.array([0], dtype=np.int64), excluded_parent_keys_by_mol=None,
    )
    assert nm_h == 0 and nf_h == 0 and top_f_h["q_novel"] == []

    # Case D: Leak guard — excluded_parent_keys_by_mol blocks proposal
    top_f_e: dict[str, list[int]] = {"q_novel": []}
    nm_e, nf_e = DRS._apply_novel_formula_rescue(
        ["q_novel"], top_f_e, {}, {},
        spec_p, flat_spec, ref, pidx, idx, opts=opts,
        hidden=None, excluded_parent_keys_by_mol={"q_novel": {par_key}},
    )
    assert nm_e == 0 and nf_e == 0 and top_f_e["q_novel"] == []


def test_51b_b1_reads_upstream_formula_record_ppm_and_timstof_offset(tmp_path: Path) -> None:
    """B1: isomer_rank stage kwargs omit formula-stage ppm & timstof_ppm_offset; rescue must read them
    from the upstream c_record -> formula_rank/record.json -> formula/record.json chain."""
    f_dir = tmp_path / "formula"
    fr_dir = tmp_path / "formula_rank"
    f_dir.mkdir()
    fr_dir.mkdir()
    (f_dir / "record.json").write_text(
        json.dumps({
            "stage": "formula",
            "config": {"ppm": 15.0, "timstof_ppm_offset": 1.45, "precision_decimals": 4},
        }),
        encoding="utf-8",
    )
    (fr_dir / "record.json").write_text(
        json.dumps({
            "stage": "formula_rank",
            "config": {
                "formula_rank_mode": "window5_prior_ppm",
                "chance_window": 5.0,
                "prior": 0.12,
                "ppm_penalty": {"free": 3.0, "slope": 0.03, "cap": 0.50},
            },
            "input": {"formulas": str(f_dir)},
        }),
        encoding="utf-8",
    )
    c_record = {"stage": "formula_to_isomer", "input": {"scores": str(fr_dir)}}
    # Build real isomer_rank opts from the hygiene profile (which does NOT contain formula-stage ppm/offset)
    opts = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c_reach_v3_p12_hygiene").to_stage_kwargs(include_defaults=True)
    assert "ppm" not in opts and "timstof_ppm_offset" not in opts

    resolved = DRS._resolve_upstream_formula_config(c_record, opts)
    assert resolved["ppm"] == pytest.approx(15.0)
    assert resolved["timstof_ppm_offset"] == pytest.approx(1.45)
    assert resolved["precision_decimals"] == 4
    assert resolved["scorer_cfg"]["mode"] == "window5_prior_ppm"
    assert resolved["scorer_cfg"]["chance_window"] == pytest.approx(5.0)
    assert resolved["scorer_cfg"]["density_prior"] == pytest.approx(0.12)
    assert resolved["scorer_cfg"]["ppm_penalty_cap"] == pytest.approx(0.50)


def test_51b_b1_prime_relative_chain_and_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """B1': relative chain paths resolve against main checkout (INPUTS.parent) regardless of CWD/worktree ROOT,
    and unresolvable input.scores or input.formulas raise FileNotFoundError fail-closed."""
    fake_main = tmp_path / "main_checkout"
    fake_wt = tmp_path / "worktree_checkout"
    other_cwd = tmp_path / "somewhere_else"
    fake_wt.mkdir()
    other_cwd.mkdir()

    rel_f = Path("build/eval_runs/ds1/formula")
    rel_fr = Path("build/eval_runs/ds1/formula_rank")
    (fake_main / rel_f).mkdir(parents=True)
    (fake_main / rel_fr).mkdir(parents=True)
    (fake_main / rel_f / "record.json").write_text(
        json.dumps({"stage": "formula", "config": {"ppm": 10.0, "timstof_ppm_offset": 0.0, "precision_decimals": None}}),
        encoding="utf-8",
    )
    (fake_main / rel_fr / "record.json").write_text(
        json.dumps({
            "stage": "formula_rank",
            "config": {"chance_window": None, "prior": 0.0},
            "input": {"formulas": str(rel_f)},
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(DRS, "ROOT", fake_wt)
    monkeypatch.setattr(DRS, "INPUTS", fake_main / "build")
    monkeypatch.chdir(other_cwd)

    opts = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c_reach_v3_p12_hygiene").to_stage_kwargs(include_defaults=True)
    c_rec = {"stage": "formula_to_isomer", "input": {"scores": str(rel_fr)}}
    resolved = DRS._resolve_upstream_formula_config(c_rec, opts)
    assert resolved["ppm"] == pytest.approx(10.0)
    assert resolved["timstof_ppm_offset"] == pytest.approx(0.0)
    assert resolved["scorer_cfg"]["mode"] == "legacy"
    assert resolved["scorer_cfg"]["ppm_penalty_cap"] == pytest.approx(0.0)

    # Unresolvable c_record['input']['scores'] fails closed
    with pytest.raises(FileNotFoundError, match="formula_rank record.json not found"):
        DRS._resolve_upstream_formula_config({"input": {"scores": "build/nonexistent/formula_rank"}}, opts)

    # Unresolvable formula_rank['input']['formulas'] fails closed
    bad_fr = fake_main / "build/eval_runs/ds_bad/formula_rank"
    bad_fr.mkdir(parents=True)
    (bad_fr / "record.json").write_text(
        json.dumps({"stage": "formula_rank", "config": {}, "input": {"formulas": "build/nonexistent/formula"}}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="formula record.json not found"):
        DRS._resolve_upstream_formula_config({"input": {"scores": "build/eval_runs/ds_bad/formula_rank"}}, opts)


def test_51b_b2_ppm_penalty_apples_to_apples_gate(tmp_path: Path) -> None:
    """B2: novel_llr > best_known_llr must compare penalized LLR against penalized LLR."""
    from pipeline.formula_rank import score as fscore, spectra as fspec

    idx, ref, _, flat_spec, _, tgt_fk, tgt_mass = _build_51b_fixture(tmp_path)
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)

    # Shift precursor m/z by +10 ppm (inside +-15 ppm, triggers capped 0.50 ppm penalty!)
    shifted_mz = (tgt_mass + PROTON) * (1.0 + 10.0e-6)
    spec_p = tmp_path / "spectra_shifted.parquet"
    q_mzs = flat_spec["mz"].tolist()
    q_its = flat_spec["it"].tolist()
    pq.write_table(
        pa.table({
            "molecule_id": ["q_novel"],
            "adduct": ["M+H"],  # non-canonical spelling also tests W1 norm_adduct!
            "precursor_mz": [shifted_mz],
            "ms2_mzs": [q_mzs],
            "ms2_normalized_intensities": [q_its],
            "instrument_type": ["QTOF"],
        }),
        spec_p,
    )
    flat_shifted = dict(flat_spec)
    flat_shifted["precursor_mz"] = np.array([shifted_mz], dtype=np.float64)

    # Compute exact raw vs penalized LLR for tgt_fk
    usable = fspec.spectra_of_specs([(q_mzs, q_its, shifted_mz, "[M+H]+")])
    counts = rules.unpack_keys(np.array([tgt_fk], dtype=np.uint64))
    sc_raw = fscore.formula_scores(counts, usable, window=5.0, prior=0.12)
    llr_raw = float(sc_raw[0, fscore.SCORES.index("llr")])
    llr_pen = llr_raw - 0.50  # 10 ppm -> 0.03 * 7^2 = 1.47 -> capped at 0.50

    opts = {
        "reach_novel_formula_rescue": True,
        "reach_novel_formula_min_mass": 400.0,
        "reach_novel_formula_min_modcos": 0.65,
        "reach_novel_formula_max_formulas": 2,
        "ppm": 15.0,
    }

    # Gate threshold strictly between llr_pen and llr_raw: MUST NOT trigger!
    mid_thr = llr_pen + 0.15
    assert llr_pen < mid_thr < llr_raw
    top_f_no: dict[str, list[int]] = {"q_novel": [99999]}
    fk_map_no: dict[tuple[str, int], tuple[float, int]] = {("q_novel", 99999): (mid_thr, 1)}
    nm_no, nf_no = DRS._apply_novel_formula_rescue(
        ["q_novel"], top_f_no, fk_map_no, {"q_novel": mid_thr},
        spec_p, flat_shifted, ref, pidx, idx, opts=opts, hidden=None, excluded_parent_keys_by_mol=None,
    )
    assert nm_no == 0 and nf_no == 0 and top_f_no["q_novel"] == [99999]

    # Gate threshold below llr_pen: MUST trigger and store exact penalized LLR with distinct rank 2!
    low_thr = llr_pen - 0.15
    top_f_yes: dict[str, list[int]] = {"q_novel": [99999]}
    fk_map_yes: dict[tuple[str, int], tuple[float, int]] = {("q_novel", 99999): (low_thr, 1)}
    nm_yes, nf_yes = DRS._apply_novel_formula_rescue(
        ["q_novel"], top_f_yes, fk_map_yes, {"q_novel": low_thr},
        spec_p, flat_shifted, ref, pidx, idx, opts=opts, hidden=None, excluded_parent_keys_by_mol=None,
    )
    assert nm_yes == 1 and nf_yes >= 1 and tgt_fk in top_f_yes["q_novel"]
    stored_llr, stored_rank = fk_map_yes[("q_novel", tgt_fk)]
    assert stored_llr == pytest.approx(llr_pen, abs=1e-5)
    assert stored_rank == 2


def test_51a_w2_missing_e180_file_raises_fail_closed(tmp_path: Path) -> None:
    """W2: reach_exclude_e180_parents=True must raise FileNotFoundError if key file is missing."""
    missing = tmp_path / "missing_e180.npy"
    with pytest.raises(FileNotFoundError, match="reach_exclude_e180_parents=True"):
        DRS._load_e180_exclude_keys({"reach_exclude_e180_parents": True, "e180_exclude_keys": str(missing)})
    assert DRS._load_e180_exclude_keys({"reach_exclude_e180_parents": False, "e180_exclude_keys": str(missing)}) is None


def test_51b_w4_nan_llr_skipped(tmp_path: Path) -> None:
    """W4: a molecule with no usable MS2 peaks (NaN LLR) must skip novel formulas rather than turn NaN into 0.0."""
    idx, ref, _, flat_spec, _, _, tgt_mass = _build_51b_fixture(tmp_path)
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    spec_p = tmp_path / "spectra_empty_ms2.parquet"
    pq.write_table(
        pa.table({
            "molecule_id": ["q_novel"],
            "adduct": ["[M+H]+"],
            "precursor_mz": [tgt_mass + PROTON],
            "ms2_mzs": [[]],  # no MS2 peaks -> spectra_of_specs returns [] -> LLR is NaN
            "ms2_normalized_intensities": [[]],
            "instrument_type": ["QTOF"],
        }),
        spec_p,
    )
    opts = {
        "reach_novel_formula_rescue": True,
        "reach_novel_formula_min_mass": 400.0,
        "reach_novel_formula_min_modcos": 0.65,
        "reach_novel_formula_max_formulas": 2,
        "ppm": 15.0,
    }
    top_f: dict[str, list[int]] = {"q_novel": []}
    nm, nf = DRS._apply_novel_formula_rescue(
        ["q_novel"], top_f, {}, {},
        spec_p, flat_spec, ref, pidx, idx, opts=opts, hidden=None, excluded_parent_keys_by_mol=None,
    )
    assert nm == 0 and nf == 0 and top_f["q_novel"] == []


# ---------------------------------------------------------------------------
# Kill-test helper unit tests (#51a, #52)
# ---------------------------------------------------------------------------

def test_51a_is_e180_parent_only() -> None:
    m = _load("pipeline/results/track2_w9e_formula_reach/run_51a_e180_parents.py", "w9e_51a_test")
    e180 = {"AAAAMGLVZZXVDT"}
    assert m._is_e180_parent_only({"best_parent_key": "AAAAMGLVZZXVDT", "has_regio": False, "has_glyco_core": False, "has_mmp_seed": False}, e180)
    assert not m._is_e180_parent_only({"best_parent_key": "AAAAMGLVZZXVDT", "has_regio": True, "has_glyco_core": False, "has_mmp_seed": False}, e180)
    assert not m._is_e180_parent_only({"best_parent_key": "OTHERKEY123456", "has_regio": False, "has_glyco_core": False, "has_mmp_seed": False}, e180)


def test_52_permanent_cation_mass_identity() -> None:
    cat_smi = "C[N+](C)(C)c1ccccc1"
    filed = structures.neutral_form(cat_smi)
    assert filed.drop is None and filed.charge == 1
    c_filed = rules.unpack_keys([filed.formula_key])[0]
    assert bool(rules.valid(c_filed)[0])
    c_cat = c_filed.copy()
    c_cat[rules.INDEX["H"]] += 1
    assert not bool(rules.parity(c_cat)[0])
    mz_cat = float(rules.mass_of(c_cat)[0]) - ELECTRON
    mz_filed_mh = float(rules.mass_of(c_filed)[0]) + PROTON
    assert abs(mz_cat - mz_filed_mh) < 1e-5
    assert abs((elements.MASS["H"] - ELECTRON) - PROTON) < 1e-5


def test_52_classify_smiles() -> None:
    m = _load("pipeline/results/track2_w9e_formula_reach/run_52_cation_parity.py", "w9e_52_test")
    r_cat = m._classify_smiles("C[N+](C)(C)C")
    assert r_cat["q"] == 1 and r_cat["cation_class"] == "quaternary_iminium_[N+]" and not r_cat["raw_parity_ok"]
    r_ox = m._classify_smiles("Oc1ccc(-c2[o+]c3cc(O)cc(O)c3cc2O)cc1")
    assert r_ox["q"] == 1 and r_ox["cation_class"] == "oxonium_flavylium_[O+]" and not r_ox["raw_parity_ok"]
    r_zwit = m._classify_smiles("C[N+](C)(C)CC(=O)[O-]")
    assert r_zwit["q"] == 0 and r_zwit["is_zwitterion"] is True and r_zwit["raw_parity_ok"] is True
