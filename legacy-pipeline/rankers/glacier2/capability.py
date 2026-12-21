"""What the GLACIER release checkpoint can simulate (results/rankers/glacier2/README.md, "What the checkpoint supports"):
its hyper-parameters, the adduct, instrument and energy inputs of the vendored model, which of those inputs training
ever exercised, and the training labels' adducts, instruments and energies.

The adduct, instrument and energy embeddings are fixed (requires_grad False) and concatenated to the atom features
before the Graphormer's atom encoder (a Linear, initialised normal(0, 0.02) by Graphormer's init). Training ran with
weight_decay 0 (Adam), so a column of that Linear whose input was always 0 never received a gradient and still holds its
initial draw: its 256 weights have a standard deviation near 0.02 (sampling SD about 0.0009). A column that moved away
from that was exercised by training. Read only: nothing is simulated here.

  .venv/bin/python -I rankers/glacier2/capability.py --out results/rankers/glacier2/capability.json
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CKPT = ROOT / "build" / "rankers" / "glacier" / "kaggle_dataset" / "glacier_msg.ckpt"
LABELS = ROOT / "build" / "rankers" / "glacier" / "downloads" / "msg_all_extracted" / "data" / "msg_all" / "labels.tsv"
NODE_FEATS = 89  # the checkpoint's node_feats: the atom features before the condition embeddings
INIT_STD = 0.02
TEST_ADDUCTS = ("[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-")
VOCAB_NAME = {"[M+CH2O2-H]-": "[M+CHO2]-", "[M-2H2O+H]+": "[M+H-2H2O]+"}  # this project's name -> the vocabulary's spelling, where they differ
STANDARD_NCE = {10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90, 100}


def column_stats(col, bias) -> dict:
    """A column's spread against Graphormer's init, and its correlation with the Linear's bias: an input that was 1 in
    every training example (the positive-mode bit) gets the bias's gradient at every step, so under Adam it moves exactly
    as the bias does (bias init 0) and its spread hardly changes; the correlation shows it. A column whose input was
    always 0 keeps its initial draw: spread near 0.02 and no correlation (sampling SD about 1/16)."""
    sd = float(col.std())
    z = (sd - INIT_STD) / (INIT_STD / math.sqrt(2 * len(col)))
    r = float(np.corrcoef(col, bias)[0, 1])
    return {"std": round(sd, 4), "mean": round(float(col.mean()), 4), "z_vs_init": round(z, 1), "corr_with_bias": round(r, 3),
            "trained": bool(abs(z) > 5 or r > 0.2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from predict.scorers.glacier import _chem as C
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    hp, sd = ck["hyper_parameters"], ck["state_dict"]
    W = sd["root_module.graph_node_feature.atom_encoder.weight"].double().numpy()
    B = sd["root_module.graph_node_feature.atom_encoder.bias"].double().numpy()
    E = sd["adduct_embedder"].double().numpy()
    n_onehot, n_multi = len(set(C.ion2onehot_pos.values())), E.shape[1] - len(set(C.ion2onehot_pos.values()))
    names = {}
    for k, v in C.ion2onehot_pos.items():
        names.setdefault(v, []).append(k)
    off = NODE_FEATS
    onehot = {"/".join(names[j]): column_stats(W[:, off + j], B) for j in range(n_onehot)}
    bits = ("positive mode", "negative mode", "+Na or +K", "+H", "-H", "+Cl", "-H2O", "-CO2")
    multi = {}
    for j in range(n_multi):
        users = sorted({names[i][0] for i in range(n_onehot) if E[i, n_onehot + j] > 0})
        multi[bits[j] if j < len(bits) else str(j)] = {**column_stats(W[:, off + n_onehot + j], B), "set_for": users}
    off_ce = off + E.shape[1]
    ce = W[:, off_ce:off_ce + 64].std(axis=0)
    off_in = off_ce + 64
    instruments = {k: column_stats(W[:, off_in + v], B) for k, v in C.instrument2onehot_pos.items()}
    node = W[:, :NODE_FEATS].std(axis=0)
    doc = {
        "checkpoint": str(CKPT.relative_to(ROOT)), "kind": ck.get("checkpoint_kind"), "epoch": ck.get("epoch"),
        "hyper_parameters": {k: hp[k] for k in ("embed_adduct", "embed_collision", "embed_instrument", "embed_elem_group", "weight_decay", "lr",
                                                "num_bins", "upper_limit", "max_broken_bonds", "hidden_size")},
        "atom_encoder": {"shape": list(W.shape), "node_feature_columns_std_range": [round(float(node.min()), 4), round(float(node.max()), 4)],
                         "init": "normal(0, 0.02) (Graphormer's init of every Linear)",
                         "untrained_rule": "a column is 'trained' when its weights' std is more than 5 sampling SDs from 0.02, or it correlates with the bias above 0.2 (an always-on input)",
                         "bias_std": round(float(B.std()), 4)},
        "adduct_onehot_columns": onehot,
        "adduct_multihot_columns": multi,
        "instrument_columns": instruments,
        "collision_energy_encoding": {
            "form": "sin/cos of the raw value divided by 10000^(2i/64), i < 32 (no unit conversion inside the model); NaN -> a zero 'merged' vector",
            "denominators_first_last": [float(sd["collision_embedder_denominators"][0]), float(sd["collision_embedder_denominators"][-1])],
            "columns_std_range": [round(float(ce.min()), 4), round(float(ce.max()), 4)],
            "merged_vector_all_zero": bool(float(sd["collision_embed_merged"].abs().sum()) == 0.0)},
    }
    lab = pd.read_csv(LABELS, sep="\t")
    lab["e"] = lab["collision_energies"].map(lambda s: [float(x) for x in ast.literal_eval(s)] if isinstance(s, str) else [])
    lab["n_e"] = lab["e"].map(len)
    lab["e0"] = lab["e"].map(lambda v: v[0] if v else np.nan)
    tr = {"file": str(LABELS.relative_to(ROOT)), "spectra": len(lab), "adducts": lab["ionization"].value_counts().to_dict(),
          "instruments": lab["instrument"].value_counts().to_dict(), "energies_per_spectrum": lab["n_e"].value_counts().to_dict(), "energy": {}}
    for inst, g in lab.groupby("instrument"):
        std = g["e0"].isin(STANDARD_NCE)
        ns = g[~std]
        tr["energy"][inst] = {"quantiles_5_25_50_75_95": [float(x) for x in g["e0"].quantile([.05, .25, .5, .75, .95])],
                              "share_at_standard_NCE_settings": round(float(std.mean()), 3),
                              "corr_with_precursor_mz_standard": round(float(np.corrcoef(g.loc[std, "e0"], g.loc[std, "precursor"])[0, 1]), 3),
                              "corr_with_precursor_mz_other": round(float(np.corrcoef(ns["e0"], ns["precursor"])[0, 1]), 3),
                              "top_values": {str(k): int(v) for k, v in g["e0"].value_counts().head(12).items()}}
    tr["reading"] = ("one value per spectrum; QTOF values are eV; Orbitrap values mix NCE-like settings (the standard ones, uncorrelated "
                     "with m/z) with m/z-correlated values consistent with ms-pred's eV conversion nce * m/z / 500 (its imputation of "
                     "MassSpecGym's missing energies, run_scripts/iceberg/msg_all/04_impute_missing_collision_energies.py)")
    doc["training_labels"] = tr
    trained = {k for k, v in onehot.items() if v["trained"]}
    plan = {}
    for ad in TEST_ADDUCTS:
        v = VOCAB_NAME.get(ad, ad)
        in_vocab = v in C.ion2onehot_pos
        col = next((k for k in onehot if v in k.split("/")), None)
        plan[ad] = {"in_vocabulary": in_vocab, "vocabulary_name": v if in_vocab else None,
                    "embedding_trained": bool(col in trained) if col else False}
    doc["test_adducts"] = plan
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({"trained_onehot": sorted(trained), "trained_multihot": [k for k, v in multi.items() if v["trained"]],
                      "trained_instruments": [k for k, v in instruments.items() if v["trained"]], "test_adducts": plan}, indent=1))


if __name__ == "__main__":
    main()
