"""The ranking stage's sets of weights and its last step (pipeline/docs/ranking-stage-decoupled.md, sections 2, 5 and 6):
which scorers a run computes and with which weights, and the combiner, the prior plus one weighted sum of the scorers,
then the order.

A run reads one set of weights (configure): a named set of weights.COMBINER (`stage.py --weights NAME`, default
weights.DEFAULT) or, for the dev readings, a file of per-molecule weights (`--weights FILE.parquet`). A set names a
weight per scorer (WEIGHT: a for the formula fit, b for the ranker's cosine, c for GLACIER's cosine, f, l and an for the
fragment, loss and analogue terms) and the prior's lambda; a weight it does not name is 0, and a scorer of weight 0 is
not computed. A set that extends another (`extends`) adds its weights to that set's and is refused once the weights
it was fitted on (`fitted_on`) have changed. A set with the fragment, loss or analogue terms names the centring its
weights were fitted with (`centring`, shortlist.CENTRINGS; a weights file's column `centring`), and runs only with it:
a run that asks for another (stage.py --centring) is refused. The `ranker` set names how the ranker's cosine pools a
molecule's spectra (`pooling`, scorers.POOLINGS: the weighted mean as scored, or capped), and every set that extends it
names the pooling it was fitted on (`fitted_on`); a dev run may ask for another pooling with every weight held
(stage.py --pooling; a weights file's column `pooling`), and its record says so. Shipped sets that extend the same base
combine by name, joined by `+` (`ranker-glacier+ranker-fragments-analogues`: combined): the base's weights and each
part's own, every number read from the set that holds it; refused when two parts weigh the same scorer or name a
constant differently. No number is written here.

The combiner: score = prior + a * formula fit + b * cosine + c * GLACIER's cosine + f * frag + l * loss + an * ana
+ e * emb + ba * batch, a scorer without a value for a row (GLACIER's outside the rows it scores) adding 0. A set with
natural-product-likeness's weight np (STRUCTURE_SCORERS; structure_prior.TERM_RULE) has np * NP-likeness of the
shortlisted rows in its prior (the stage adds it once the shortlist is drawn, and writes it in the prior column). The
output keeps the score's terms in ranked/v4's columns: formula, spectral (b * cosine), simulated (c * GLACIER's
cosine), fragment (f * frag + l * loss) and analogue (an * ana + e * emb + ba * batch), each null when its scorers are
not computed. The batch term (batch_term.py) is a second pass: it reads the order of the score with every other
scorer, so the stage combines twice when a set weighs it.

The order is one rule for every set: the library hits first (score.order), then the score descending, ties by the
formula's rank and then the candidates' order. A row beyond the shortlist has no GLACIER, fragment or analogue value:
its score is the prior and the formula and spectral terms, the shortlist's own score. With the shipped sets it is
ordered by that score among the shortlisted rows; a set that sets `shortlisted_first` (none ships) puts every
shortlisted candidate before every other one after the library hits.
"""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from pipeline.formula_rank.stage import sha256
from pipeline.isomer_rank import score as S
from pipeline.isomer_rank import weights
from pipeline.isomer_rank.scorers import POOLING_BEFORE, RANKER_COMBINE_MODES, check_pooling, check_ranker_combine
from pipeline.isomer_rank.shortlist import BEFORE, CENTRINGS, DEFAULT_PUBCHEM, STRATIFIED, TOP, check_centring, check_strategy

SCORERS = ("formula", "cosine", "glacier", "frag", "loss", "ana", "emb", "batch")  # scorers.py's, in the order the score adds them
WEIGHT = {"formula": "a", "cosine": "b", "glacier": "c", "frag": "f", "loss": "l", "ana": "an", "emb": "e", "batch": "ba"}  # each scorer's weight, by its name in a set
STRUCTURE_SCORERS = ("np", "np_annotated", "np_pubchem_only", "npflag", "npobt")  # the prior's scorers of the candidate's structure (structure_prior.py) and annotation (annotation_kind.py)
WEIGHT["np"] = "np"  # natural-product-likeness added to the prior of the shortlisted rows (the set ranker-glacier-fragments-analogues-nplike)
WEIGHT["np_annotated"] = "np_annotated"  # the class-share form's weight inside the annotated class (structure_prior.SHARE_RULE)
WEIGHT["np_pubchem_only"] = "np_pubchem_only"  # and inside the PubChem-only class
WEIGHT["npflag"] = "npflag"  # the annotated class's share divided by in_coconut or in_taxonomy (annotation_kind.RULE)
WEIGHT["npobt"] = "npobt"  # and by COCONUT's "two or more collections and obtainable" (annotation_kind.OBTAINABLE_RULE)
SHORTLIST_SCORERS = ("glacier", "frag", "loss", "ana", "emb", "np")  # the scorers that read the shortlist
CENTRED = ("frag", "loss", "ana", "emb")  # the scorers centred against the shortlisted candidates of their formula, by the set's centring
COLUMNS = (("formula", ("formula",)), ("spectral", ("cosine",)), ("simulated", ("glacier",)), ("fragment", ("frag", "loss")),
           ("analogue", ("ana", "emb", "batch")))  # ranked/v4's term columns and the scorers each holds (the analogue column: an * ana + e * emb + ba * batch)
EMBEDDING_CONSTANTS = ("embedding_k", "embedding_tau", "embedding_eps")  # the embedding-analogue scorer's constants (embedding_term.py), as its set names them
SECOND_PASS = ("batch",)  # the scorers that read the first pass's order (the score with them at 0): batch_term.py
BASE = "ranker"  # the set the others extend
JOIN = "+"  # shipped sets combined by name (combined)
FITTED_ON = ("a", "lambda", "b", "ranker_sha256", "pooling")  # what a set that extends the base was fitted on: the base's weights, checkpoint and pooling
FORMULA_ONLY = "formula-only"  # the set that needs no spectrum model (no torch, no RDKit, no checkpoint)
NO_COSINE_RULE = ("a molecule without a ranker cosine for any candidate (none of its spectra has a finite embedding) is scored with the "
                  "formula-only set's a and lambda and no spectral term (b 0, the cosine 0, the spectral column null); every other scorer of the "
                  "set, GLACIER's term included, applies to it as to the others, over its shortlist by that score")
ORDER_RULE = ("library cosine >= cutoff first, by the cosine descending; then every other candidate by score descending; ties: formula_rank, "
              "then the candidates' contract order")


@dataclass(frozen=True)
class Configuration:
    """One run's set of weights. `weights` maps each scorer of SCORERS to its weight (a number, or one per molecule; 0
    for a scorer the set does not use), `lam` is the prior's literature weight; `scorers` the scorers computed (those of
    a weight other than 0); `shortlist` the candidates per molecule the shortlist scorers read (None without such a
    scorer) and `shortlist_weights` the frozen a, lambda and b of the shortlist's score; `glacier` GLACIER's setting
    (its checkpoint's SHA-256, adduct, energy, instrument) when the set uses it; `ranker` the ranker's setting (the
    checkpoint's SHA-256 and file, the adduct weights); `eps` the fragment and analogue scorers' constants; `info` the
    weights' description for the record; `centring` the centring of the fragment, loss and analogue scorers
    (shortlist.CENTRINGS; None for a set without them). The pooling of the ranker's cosine is ranker["pooling"]."""
    name: str
    weights: dict
    lam: object
    q: float
    scorers: tuple
    shortlist: int | None
    shortlist_weights: dict | None
    shortlisted_first: bool
    glacier: dict | None
    ranker: dict
    per_molecule: bool
    eps: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    centring: str | None = None
    shortlist_strategy: str = TOP
    shortlist_pubchem: int | None = None
    shortlist_max_annotated: int | None = None
    shortlist_adaptive_threshold: int | None = None
    shortlist_large_size: int | None = None
    npflag_shortlist_scale: float | None = None
    shortlist_annotated_quota: int | None = None
    loss_weight_floor: float | None = None
    fragment_rules_v2: bool = False

    def describe(self) -> dict:
        """The set for the record (the weights themselves are in config.weights)."""
        out = {"name": self.name, "scorers": list(self.scorers), "weights": {k: WEIGHT[k] for k in self.scorers}, "shortlist": self.shortlist,
               "shortlist_strategy": self.shortlist_strategy if self.shortlist is not None else None,
               "centring": self.centring, "pooling": self.ranker.get("pooling") if "cosine" in self.scorers else None,
               "shortlisted_first": self.shortlisted_first, "order": ORDER_RULE, "no_cosine_rule": NO_COSINE_RULE}
        if self.shortlist is not None and self.shortlist_strategy == STRATIFIED:
            out["shortlist_pubchem"] = self.shortlist_pubchem
            out["shortlist_max_annotated"] = self.shortlist_max_annotated
        if self.shortlist is not None and self.shortlist_adaptive_threshold is not None:
            out["shortlist_adaptive_threshold"] = self.shortlist_adaptive_threshold
            out["shortlist_large_size"] = self.shortlist_large_size
        if self.shortlist is not None and self.shortlist_annotated_quota is not None:
            out["shortlist_annotated_quota"] = self.shortlist_annotated_quota
        if self.npflag_shortlist_scale is not None:
            out["npflag_shortlist_scale"] = self.npflag_shortlist_scale
        if self.loss_weight_floor is not None:
            out["loss_weight_floor"] = self.loss_weight_floor
        if self.fragment_rules_v2:
            out["fragment_rules_v2"] = True
        if "cosine" in self.scorers and (self.ranker.get("ranker_combine") or "mean") != "mean":
            out["ranker_combine"] = self.ranker["ranker_combine"]
        if "cosine" in self.scorers and self.ranker.get("instrument_override") is not None:
            out["ranker_instrument_override"] = self.ranker["instrument_override"]
        if "cosine" in self.scorers and (self.ranker.get("adduct_weights") or "legacy") != "legacy":
            out["adduct_weights"] = self.ranker["adduct_weights"]
        return out


# --------------------------------------------------------------------------------------------- the sets of weights

def names() -> list[str]:
    return list(weights.COMBINER)


def resolve(name: str) -> dict:
    """A shipped set's block with the set it extends merged under it (its own entries win), and the base's name and
    provenance kept apart; or shipped sets joined by JOIN, combined. Refused: an unknown name, and a set fitted on other
    weights of its base than the shipped ones."""
    if JOIN in name:
        return combined(name)
    if name not in weights.COMBINER:
        raise ValueError(f"no set of weights named {name!r}: one of {names()} (pipeline/isomer_rank/weights.py), or a weights file")
    block = weights.COMBINER[name]
    base = block.get("extends")
    if base is None:
        return {**block}
    b = resolve(base)
    now = {k: b.get(k) for k in FITTED_ON}
    if {k: block.get("fitted_on", {}).get(k) for k in FITTED_ON} != now:
        raise ValueError(f"the set {name!r} was fitted on other weights of {base!r} ({block.get('fitted_on')}) than the shipped ones ({now}): "
                         "fit it again (pipeline/isomer_rank/fit.py, or for GLACIER's weight pipeline/results/simulated_feature/scripts/glacier_feature.py)")
    if float(block.get("c", 0.0)) < 0:
        raise ValueError(f"the set {name!r}: GLACIER's weight c {block['c']} is negative; its rows beyond the shortlist would rise above it")
    out = {**{k: v for k, v in b.items() if k != "provenance"}, **{k: v for k, v in block.items() if k not in ("extends", "fitted_on")},
           "base_provenance": b.get("provenance")}
    return out


def combined(name: str) -> dict:
    """Two or more shipped sets that extend BASE, joined by JOIN, as one set: BASE's weights and constants, and each
    part's own weights and constants (its block without `extends`, `fitted_on` and the provenance), each read from the
    set that holds it, so that no number is written anywhere. Each part is resolved first, so a stale part is refused
    as on its own. Refused: fewer than two parts, a part named twice, a part that is not a shipped set extending BASE,
    two parts that weigh the same scorer, two parts that name one constant (the shortlist, the centring, ...)
    differently. The provenance is each part's, by name."""
    parts = name.split(JOIN)
    if len(parts) < 2 or len(set(parts)) != len(parts) or not all(parts):
        raise ValueError(f"{name!r}: sets are combined as two or more different names joined by {JOIN!r}")
    for p in parts:
        if p not in weights.COMBINER:
            raise ValueError(f"{name!r}: no set of weights named {p!r}: one of {names()}")
        if weights.COMBINER[p].get("extends") != BASE:
            raise ValueError(f"{name!r}: only sets that extend {BASE!r} combine; {p!r} does not")
    for p in parts:
        resolve(p)  # a stale part is refused here
    out = {k: v for k, v in resolve(BASE).items() if k != "provenance"}
    owner: dict = {}
    letters = set(WEIGHT.values())
    for p in parts:
        for k, v in weights.COMBINER[p].items():
            if k in ("extends", "fitted_on", "provenance"):
                continue
            if k in owner and k in letters:
                raise ValueError(f"{name!r}: {owner[k]!r} and {p!r} both weigh the scorer of {k!r}")
            if k in owner and out[k] != v:
                raise ValueError(f"{name!r}: {owner[k]!r} and {p!r} name {k!r} differently ({out[k]!r}, {v!r})")
            out[k] = v
            owner.setdefault(k, p)
    out["provenance"] = {p: weights.COMBINER[p].get("provenance") for p in parts}
    out["base_provenance"] = weights.COMBINER[BASE].get("provenance")
    out["combined_from"] = parts
    return out


def holder(letter: str) -> str | None:
    """The shipped set whose own block names the weight `letter` with the fewest other weights, then the fewest other
    entries (its constants serve a weights file): GLACIER's c from ranker-glacier, the fragment sets' f and l from
    ranker-fragments, the analogue set's an from ranker-fragments-analogues; a set that names several of them
    (ranker-glacier-fragments-analogues) holds the same constants and never serves."""
    letters = set(WEIGHT.values())
    found = [n for n, b in weights.COMBINER.items() if letter in b and "extends" in b]
    return min(found, key=lambda n: (len(letters & set(weights.COMBINER[n])), len(weights.COMBINER[n]))) if found else None


def read_weights(path, molecules: list[str], q: float) -> tuple[dict, object, dict]:
    """A dev weights file (one row per molecule: molecule_id, a, lambda, q and any of b, c, f, l, an; a weight not there
    is 0; and `centring`, the centring its fragment and analogue weights were fitted with, and `pooling`, the pooling of
    the ranker's cosine, one value each for every row): the weights per scorer, lambda, and the file's description (its
    `centring` and `pooling`: None when the file names none)."""
    w = pq.read_table(path).to_pandas()
    if not {"molecule_id", "a", "lambda", "q"} <= set(w.columns) or w.molecule_id.duplicated().any():
        raise ValueError(f"{path}: a weights file has one row per molecule with molecule_id, a, lambda and q (and any of b, c, f, l, an)")
    if ("f" in w.columns) != ("l" in w.columns):
        raise ValueError(f"{path}: the fragment weights f and l go together")
    if not np.allclose(w.q.to_numpy(np.float64), q, rtol=0, atol=1e-9):
        raise ValueError(f"{path}: weights fitted at q {sorted(set(w.q))}, the stage runs at q {q}")
    centring = None
    if "centring" in w.columns:
        named = sorted(set(w.centring.astype(str)))
        if len(named) != 1:
            raise ValueError(f"{path}: one centring for every molecule, not {named}")
        centring = check_centring(named[0])
    pooling = None
    if "pooling" in w.columns:
        named = sorted(set(w.pooling.astype(str)))
        if len(named) != 1:
            raise ValueError(f"{path}: one pooling for every molecule, not {named}")
        pooling = check_pooling(named[0])
    w = w.set_index("molecule_id")
    missing = [m for m in molecules if m not in w.index]
    if missing:
        raise ValueError(f"{path} has no weights for {len(missing)} molecules (e.g. {missing[:3]})")
    w = w.loc[molecules]
    out = {k: (w[WEIGHT[k]].to_numpy(np.float64) if WEIGHT[k] in w.columns else 0.0) for k in SCORERS + STRUCTURE_SCORERS}
    if any(WEIGHT[k] in w.columns for k in ("np_annotated", "np_pubchem_only", "npflag", "npobt")):
        raise ValueError(f"{path}: the class-share form's weights (np_annotated, np_pubchem_only, npflag, npobt) are a shipped set's, not a weights file's")
    lam = w["lambda"].to_numpy(np.float64)
    named = ["a", "lambda"] + [x for x in ("b", "c", "f", "l", "an", "e", "ba", "np") if x in w.columns]
    info = {"path": str(path), "sha256": sha256(path), "per_molecule": True, "distinct_weights": int(len(w[named].drop_duplicates())),
            **{x: {"min": float(w[x].min()), "max": float(w[x].max())} for x in named if len(w)},
            "folds": sorted(int(f) for f in w.fold.unique()) if "fold" in w.columns else None, "centring": centring, "pooling": pooling}
    return out, lam, info


def organism_exponent(weights_file, molecules: list[str]) -> tuple:
    """The organism prior's exponent (score.organism_spread): per molecule from a weights file's column `organism`, else
    the shipped weights.ORGANISM (0: off); and its description for the record."""
    shipped = float(getattr(weights, "ORGANISM", 0.0))
    if weights_file is not None:
        w = pq.read_table(weights_file).to_pandas()
        if "organism" in w.columns:
            v = w.set_index("molecule_id").loc[molecules].organism.to_numpy(np.float64)
            return v, {"exponent": "per molecule", "min": float(v.min()) if len(v) else None, "max": float(v.max()) if len(v) else None,
                       "rule": S.ORGANISM_RULE}
    return shipped, {"exponent": shipped, "rule": S.ORGANISM_RULE}


def is_file(choice) -> bool:
    """Whether `--weights` names a weights file rather than a shipped set."""
    return choice is not None and (isinstance(choice, Path) or str(choice).endswith(".parquet") or str(choice) not in weights.COMBINER and Path(choice).exists())


def used(w) -> bool:
    return bool(np.any(np.asarray(w, np.float64) != 0))


def configure(choice, molecules: list[str], q: float, log=print, centring: str | None = None, pooling: str | None = None,
              shortlist_strategy: str | None = None, shortlist_pubchem: int | None = None,
              shortlist_max_annotated: int | None = None, npflag_before_shortlist: bool | None = None,
              adduct_weights: str | None = None,
              shortlist_size: int | None = None, shortlist_adaptive_threshold: int | None = None,
              shortlist_large_size: int | None = None, npflag_shortlist_scale: float | None = None,
              loss_weight_floor: float | None = None, fragment_rules_v2: bool = False,
              ranker_combine: str | None = None, ranker_instrument_override: str | None = None,
              npobt_before_shortlist: bool | None = None,
              shortlist_annotated_quota: int | None = None) -> Configuration:
    """The set of weights a run reads: `choice` a name of weights.COMBINER (None: weights.DEFAULT) or a dev weights file
    (which brings its own checkpoint's cosines: the shipped checkpoint is not required of it; its scorers' constants
    are those of the shipped sets that hold them, its centring its own column). `centring` (dev readings) is the
    centring the run must use: refused when the set's weights were fitted with another, or when the set has no scorer
    it applies to. `pooling` (dev readings) pools the ranker's cosine another way than the set's, every weight held;
    refused for a set without the ranker's cosine."""
    choice = weights.DEFAULT if choice is None else choice
    if centring is not None:
        check_centring(centring)
    if is_file(choice):
        by_scorer, lam, info = read_weights(choice, molecules, q)
        name = str(choice)
        consts = {k: v for k, v in resolve(BASE).items()} if BASE in weights.COMBINER else {}
        for letter, of in (("c", ("glacier",)), ("f", ("frag", "loss")), ("an", ("ana",)), ("e", ("emb",)), ("ba", ("batch",)), ("np", ("np",))):  # f's set holds the constants of frag and loss
            h = holder(letter)
            if h is not None and any(used(by_scorer[k]) for k in of):
                consts.update({k: v for k, v in resolve(h).items() if k not in ("a", "lambda", "b", "c", "f", "l", "an", "e", "ba", "np", "centring", "provenance",
                                                                                "base_provenance")})
        consts["ranker_sha256"] = None
        consts.pop("centring", None)
        if info["centring"] is not None:
            consts["centring"] = info["centring"]
        if info["pooling"] is not None:
            consts["pooling"] = info["pooling"]
        per_molecule = True
    else:
        consts = resolve(str(choice))
        name = str(choice)
        by_scorer = {k: float(consts.get(WEIGHT[k], 0.0)) for k in SCORERS + STRUCTURE_SCORERS}
        lam = float(consts["lambda"])
        info = {"per_molecule": False, "set": name, **{WEIGHT[k]: v for k, v in by_scorer.items() if v != 0}, "lambda": lam,
                "fitted_at_q": consts["q"], "provenance": consts.get("provenance"),
                **({"combined_from": consts["combined_from"]} if consts.get("combined_from") else {}),
                **({"provenance_of_" + BASE: consts["base_provenance"]} if consts.get("base_provenance") else {})}
        per_molecule = False
        if abs(q - consts["q"]) > 1e-9:
            log(f"  the set {name!r} was fitted at q {consts['q']:.4f}; this run is at q {q:.4f}")
    if loss_weight_floor is not None:
        if isinstance(loss_weight_floor, (bool, np.bool_)):
            raise ValueError(f"{name}: loss_weight_floor {loss_weight_floor!r} must be a finite float")
        try:
            lwf = float(loss_weight_floor)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}: loss_weight_floor {loss_weight_floor!r} must be a finite float") from exc
        if not np.isfinite(lwf):
            raise ValueError(f"{name}: loss_weight_floor {loss_weight_floor!r} must be a finite float")
        loss_weight_floor = lwf
        if used(by_scorer["loss"]):
            raw_l = by_scorer["loss"]
            clamped_l = float(max(raw_l, lwf)) if np.ndim(raw_l) == 0 else np.maximum(np.asarray(raw_l, np.float64), lwf)
            info["loss_weight_floor"] = lwf
            info["loss_weight_before_floor"] = float(raw_l) if np.ndim(raw_l) == 0 else {"min": float(np.min(raw_l)), "max": float(np.max(raw_l))}
            by_scorer["loss"] = clamped_l
            if not per_molecule:
                info["l"] = float(clamped_l)
    scorers = tuple(k for k in SCORERS + STRUCTURE_SCORERS if used(by_scorer[k]))
    if "formula" not in scorers:
        raise ValueError(f"{name}: a set of weights without the formula fit (a = 0)")
    fitted_with = set_centring(name, consts, scorers, per_molecule, info)
    if centring is not None and fitted_with is None:
        raise ValueError(f"{name}: no scorer of this set is centred (the fragment, loss and analogue terms are): a centring does not apply to it")
    if centring is not None and centring != fitted_with:
        raise ValueError(f"the set {name!r} was fitted with the {fitted_with} centring and runs only with it, not the {centring} centring: fit its weights "
                         f"again under the {centring} centring (pipeline/isomer_rank/fit.py --fit fragments --centring {centring}) and run those")
    if any(k in scorers for k in SHORTLIST_SCORERS) and "cosine" not in scorers:
        raise ValueError(f"{name}: the shortlist scorers read the shortlist by the ranker's score; this set has no ranker weight b")
    size = int(consts["shortlist"]) if any(k in scorers for k in SHORTLIST_SCORERS) else None
    eps = {}
    if fragment_rules_v2 and not ({"frag", "loss"} & set(scorers)):
        raise ValueError(f"{name}: fragment_rules_v2 applies only to a set with frag or loss")
    if "frag" in scorers or "loss" in scorers:
        from pipeline.isomer_rank import fragment_term
        eps["frag"] = consts.get("eps", fragment_term.EPS)
        if consts.get("fragment_water"):  # the water rule (fragments.ion_table): a fragment's ions less up to that many waters
            eps["frag_water"] = int(consts["fragment_water"])
        if fragment_rules_v2:
            eps["frag_rules_v2"] = True
            info["fragment_rules_v2"] = True
    if "ana" in scorers:
        from pipeline.isomer_rank import analogue_term
        eps["ana"] = consts.get("analogue_eps", analogue_term.EPS)
        form = analogue_term.check_form(consts.get("analogue_form"))
        if form is not None:  # another form of the analogue term than the shipped one (analogue_term.py, "The form of the term")
            eps["ana_form"] = form
    if "emb" in scorers:  # the embedding-analogue scorer's constants (a dict under "emb")
        missing = [k for k in EMBEDDING_CONSTANTS if k not in consts]
        if missing:
            raise ValueError(f"{name}: the embedding-analogue weight e needs its constants {missing} (embedding_term.py)")
        eps["emb"] = {k: consts[k] for k in EMBEDDING_CONSTANTS}
    if "batch" in scorers:
        from pipeline.isomer_rank import batch_term
        if consts.get("batch_rule") != batch_term.RULE:
            raise ValueError(f"{name}: its batch weight ba was fitted for another rule of the batch term than batch_term.RULE")
        eps["batch"] = consts.get("batch_eps", batch_term.EPS)
    glacier = ({k: consts[k] for k in ("glacier_sha256", "adduct", "energy_ev", "instrument")} if "glacier" in scorers else None)
    ranker = {k: consts.get(k) for k in ("ranker_sha256", "ranker_file", "adduct_weights", "adduct_weights_table")}
    if consts.get("ranker_files"):  # a set that names several checkpoints (scorers.checkpoint_mean)
        ranker.update({k: consts[k] for k in ("ranker_files", "ranker_sha256s", "ranker_combine", "ranker_scales") if k in consts})
    ranker["pooling"] = check_pooling(consts.get("pooling") or POOLING_BEFORE)
    if pooling is not None:
        check_pooling(pooling)
        if "cosine" not in scorers:
            raise ValueError(f"{name}: a pooling of the ranker's cosine does not apply to a set without it")
        if pooling != ranker["pooling"]:
            info["pooling_asked"] = {"run": pooling, "set": ranker["pooling"], "rule": "every weight held; the ranker's cosine pooled as the run asks "
                                                                                       "(stage.py --pooling), in the shortlist and the combiner alike"}
        ranker["pooling"] = pooling
    if adduct_weights is not None:
        from pipeline.isomer_rank.contrastive import resolve_adduct_weights
        resolve_adduct_weights(adduct_weights)
        if "cosine" not in scorers:
            raise ValueError(f"{name}: adduct_weights does not apply to a set without the ranker's cosine")
        if adduct_weights != (ranker.get("adduct_weights") or "legacy"):
            info["adduct_weights_asked"] = {"run": adduct_weights, "set": ranker.get("adduct_weights") or "legacy"}
        ranker["adduct_weights"] = adduct_weights
        ranker["adduct_weights_table"] = None
    elif "cosine" in scorers and ranker.get("adduct_weights_table") is None and ranker.get("adduct_weights") is not None:
        from pipeline.isomer_rank.contrastive import resolve_adduct_weights
        resolve_adduct_weights(ranker["adduct_weights"])
    if ranker_combine is not None:
        check_ranker_combine(ranker_combine)
        if "cosine" not in scorers:
            raise ValueError(f"{name}: ranker_combine does not apply to a set without the ranker's cosine")
        if ranker_combine != "mean" and not ranker.get("ranker_files"):
            raise ValueError(f"{name}: ranker_combine={ranker_combine!r} applies only to a multi-checkpoint ranker set")
        if ranker_combine != (ranker.get("ranker_combine") or "mean"):
            info["ranker_combine_asked"] = {"run": ranker_combine, "set": ranker.get("ranker_combine") or "mean"}
        if ranker.get("ranker_files"):
            ranker["ranker_combine"] = ranker_combine
    eff_rk_inst = ranker_instrument_override if ranker_instrument_override is not None else consts.get("ranker_instrument_override")
    if eff_rk_inst is not None:
        from pipeline import config as CFG
        eff_rk_inst = str(eff_rk_inst).strip() or None
        if eff_rk_inst is not None:
            if eff_rk_inst not in CFG.INSTRUMENT_OVERRIDES:
                raise ValueError(f"{name}: ranker_instrument_override {eff_rk_inst!r} must be one of {CFG.INSTRUMENT_OVERRIDES}")
            if "cosine" not in scorers:
                raise ValueError(f"{name}: ranker_instrument_override does not apply to a set without the ranker's cosine")
            ranker["instrument_override"] = eff_rk_inst
            info["ranker_instrument_override"] = eff_rk_inst
    if {"np_annotated", "np_pubchem_only"} & set(scorers):
        info["np_before_shortlist"] = bool(consts.get("np_before_shortlist", False))
    if {"npflag", "npobt"} & set(scorers):
        if npflag_before_shortlist is not None and not isinstance(npflag_before_shortlist, (bool, np.bool_)):
            raise ValueError(f"{name}: npflag_before_shortlist {npflag_before_shortlist!r} must be a boolean or None")
        info["npflag_before_shortlist"] = (bool(consts.get("npflag_before_shortlist", False))
                                           if npflag_before_shortlist is None else bool(npflag_before_shortlist))
    elif npflag_before_shortlist is not None:
        raise ValueError(f"{name}: npflag_before_shortlist applies only to a set with npflag or npobt")
    if "npobt" in scorers:
        if npobt_before_shortlist is not None and not isinstance(npobt_before_shortlist, (bool, np.bool_)):
            raise ValueError(f"{name}: npobt_before_shortlist {npobt_before_shortlist!r} must be a boolean or None")
        info["npobt_before_shortlist"] = (
            bool(consts.get("npobt_before_shortlist", info.get("npflag_before_shortlist", False)))
            if npobt_before_shortlist is None else bool(npobt_before_shortlist)
        )
    elif npobt_before_shortlist is not None:
        raise ValueError(f"{name}: npobt_before_shortlist applies only to a set with npobt")
    if npflag_shortlist_scale is not None:
        if isinstance(npflag_shortlist_scale, (bool, np.bool_)):
            raise ValueError(f"{name}: npflag_shortlist_scale {npflag_shortlist_scale!r} must be a finite float in (0, 1]")
        try:
            sc_f = float(npflag_shortlist_scale)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}: npflag_shortlist_scale {npflag_shortlist_scale!r} must be a finite float in (0, 1]") from exc
        if not np.isfinite(sc_f) or not (0.0 < sc_f <= 1.0):
            raise ValueError(f"{name}: npflag_shortlist_scale {npflag_shortlist_scale!r} must be a finite float in (0, 1]")
        if size is None or not ({"npflag", "npobt"} & set(scorers)) or not (info.get("npflag_before_shortlist", False) or info.get("npobt_before_shortlist", False)):
            raise ValueError(f"{name}: npflag_shortlist_scale requires npflag_before_shortlist=True or npobt_before_shortlist=True on a shortlist set with npflag/npobt")
        npflag_shortlist_scale = sc_f
        info["npflag_shortlist_scale"] = sc_f
    strategy = check_strategy(shortlist_strategy if shortlist_strategy is not None else consts.get("shortlist_strategy", TOP))
    if size is None and strategy == STRATIFIED:
        raise ValueError(f"{name}: shortlist_strategy={STRATIFIED!r} applies only to a set with a shortlist scorer")
    if shortlist_size is not None:
        if isinstance(shortlist_size, (bool, np.bool_)) or not isinstance(shortlist_size, (int, np.integer)) or int(shortlist_size) < 25:
            raise ValueError(f"{name}: shortlist_size {shortlist_size!r} must be an integer >= 25")
        if size is None:
            raise ValueError(f"{name}: shortlist_size applies only to a set with a shortlist scorer")
        if strategy == STRATIFIED:
            raise ValueError(f"{name}: shortlist_size cannot be combined with shortlist_strategy={STRATIFIED!r}")
        if int(shortlist_size) != size:
            info["shortlist_size_override"] = int(shortlist_size)
        size = int(shortlist_size)
    if shortlist_annotated_quota is not None:
        if (isinstance(shortlist_annotated_quota, (bool, np.bool_))
                or not isinstance(shortlist_annotated_quota, (int, np.integer))
                or int(shortlist_annotated_quota) < 1):
            raise ValueError(f"{name}: shortlist_annotated_quota {shortlist_annotated_quota!r} must be an integer >= 1")
        if size is None:
            raise ValueError(f"{name}: shortlist_annotated_quota applies only to a set with a shortlist scorer")
        if strategy != TOP:
            raise ValueError(f"{name}: shortlist_annotated_quota applies only when shortlist_strategy={TOP!r}")
        shortlist_annotated_quota = int(shortlist_annotated_quota)
        info["shortlist_annotated_quota"] = shortlist_annotated_quota
    if shortlist_adaptive_threshold is not None or shortlist_large_size is not None:
        if shortlist_adaptive_threshold is None or shortlist_large_size is None:
            raise ValueError(f"{name}: shortlist_adaptive_threshold and shortlist_large_size must be passed together")
        if (isinstance(shortlist_adaptive_threshold, (bool, np.bool_))
                or not isinstance(shortlist_adaptive_threshold, (int, np.integer))
                or int(shortlist_adaptive_threshold) < 1):
            raise ValueError(f"{name}: shortlist_adaptive_threshold {shortlist_adaptive_threshold!r} must be an integer >= 1")
        if (isinstance(shortlist_large_size, (bool, np.bool_))
                or not isinstance(shortlist_large_size, (int, np.integer))
                or size is None or int(shortlist_large_size) < size):
            raise ValueError(f"{name}: shortlist_large_size {shortlist_large_size!r} must be an integer >= shortlist_size ({size})")
        if strategy != TOP:
            raise ValueError(f"{name}: adaptive shortlist expansion applies only when shortlist_strategy={TOP!r}")
        shortlist_adaptive_threshold = int(shortlist_adaptive_threshold)
        shortlist_large_size = int(shortlist_large_size)
    if strategy != STRATIFIED and (shortlist_pubchem is not None or shortlist_max_annotated is not None):
        raise ValueError(f"{name}: shortlist_pubchem/shortlist_max_annotated apply only when shortlist_strategy={STRATIFIED!r}")
    sl_pubchem = (int(shortlist_pubchem) if shortlist_pubchem is not None
                  else (int(consts["shortlist_pubchem"]) if consts.get("shortlist_pubchem") is not None
                        else (DEFAULT_PUBCHEM if strategy == STRATIFIED else None)))
    sl_max_ann = (int(shortlist_max_annotated) if shortlist_max_annotated is not None
                  else (int(consts["shortlist_max_annotated"]) if consts.get("shortlist_max_annotated") is not None else None))
    if sl_pubchem is not None and sl_pubchem < 0:
        raise ValueError(f"{name}: shortlist_pubchem {sl_pubchem} must be >= 0")
    if sl_max_ann is not None and sl_max_ann < 0:
        raise ValueError(f"{name}: shortlist_max_annotated {sl_max_ann} must be >= 0")
    return Configuration(name=name, weights=by_scorer, lam=lam, q=q, scorers=scorers, shortlist=size,
                         shortlist_weights=None if size is None else {"a": by_scorer["formula"], "lambda": lam, "b": by_scorer["cosine"]},
                         shortlisted_first=bool(consts.get("shortlisted_first", False)), glacier=glacier, ranker=ranker, per_molecule=per_molecule,
                         eps=eps, info=info, centring=fitted_with, shortlist_strategy=strategy, shortlist_pubchem=sl_pubchem,
                         shortlist_max_annotated=sl_max_ann, shortlist_adaptive_threshold=shortlist_adaptive_threshold,
                         shortlist_large_size=shortlist_large_size, npflag_shortlist_scale=npflag_shortlist_scale,
                         shortlist_annotated_quota=shortlist_annotated_quota, loss_weight_floor=loss_weight_floor,
                         fragment_rules_v2=bool(fragment_rules_v2))


def set_centring(name: str, consts: dict, scorers: tuple, per_molecule: bool, info: dict) -> str | None:
    """The centring a set's weights were fitted with, the one it runs with: None for a set without a centred scorer; a
    shipped set's `centring` (a set with a centred scorer must name it); a weights file's column `centring`, or for a file
    without one the centring of every fit before the centring was named (shortlist.BEFORE, the probability centring),
    recorded as such in `info`."""
    if not set(CENTRED) & set(scorers):
        return None
    c = consts.get("centring")
    if c is None and not per_molecule:
        raise ValueError(f"the set {name!r} holds the fragment, loss or analogue terms and names no centring (`centring`: one of {list(CENTRINGS)})")
    if c is None:
        info["centring"] = BEFORE
        info["centring_rule"] = f"the file names no centring: {BEFORE}, the centring of every fit before 14 November 2026"
        return BEFORE
    return check_centring(c)


def recorded_pooling(rec: dict) -> str | None:
    """The pooling of the ranker's cosine a ranking-stage record's run used: config.configuration.pooling; for a record
    written before the pooling was named, the weighted mean when the run had the ranker's cosine, and None otherwise."""
    c = rec.get("config", {})
    conf = c.get("configuration") or {}
    if "pooling" in conf:
        return conf["pooling"]
    return POOLING_BEFORE if c.get("spectral") or (c.get("tier") or 0) >= 1 else None


def recorded_centring(rec: dict) -> str | None:
    """The centring a ranking-stage record's run used: config.configuration.centring; for a record written before the
    centring was named, the probability centring when the run computed the fragment, loss or analogue terms, and None
    otherwise."""
    c = rec.get("config", {})
    conf = c.get("configuration") or {}
    if "centring" in conf:
        return conf["centring"]
    if conf.get("scorers") is not None and "tier" not in c:
        scorers = conf["scorers"]
    else:  # a record of before 14 November 2026 names a tier: 2 and 3 computed the fragment terms (fragment_term.run_scorers)
        scorers = ["frag"] if (c.get("tier") or 0) >= 2 else []
    return BEFORE if set(CENTRED) & set(scorers) else None


def needs(cfg: Configuration, ranker, cosines, glacier, simulations=None, simulation_cache=None, obtainable=None,
          glacier_pos_checkpoint=None, glacier_neg_checkpoint=None,
          glacier_pos_simulations=None, glacier_neg_simulations=None,
          iceberg_replace: bool = False) -> list[str]:
    """What the run needs and does not have, in words (no silent fallback): torch and the ranker's checkpoint for the
    ranker's cosine (unless a cosine cache stands in), RDKit for the fingerprints, and for GLACIER's term its
    checkpoint when neither a store nor a cache could hold its simulations (with one, scorers.glacier_cosine checks the
    checkpoint once it knows what must be simulated). RDKit is looked for by the fingerprint module, the one module of
    the stage that imports it; a missing scipy fails GLACIER's import. For npobt, its table of keys: `obtainable`, or
    annotation_kind.default_table() (the built inputs'), which on Kaggle finds nothing."""
    missing = []
    rdkit = None
    if "cosine" in cfg.scorers and cosines is None:
        from pipeline.isomer_rank import fingerprint
        rdkit = fingerprint.available()
        if importlib.util.find_spec("torch") is None:
            missing.append("torch (the ranker's cosine)")
        if not rdkit:
            missing.append("RDKit (the candidates' fingerprints)")
        if cfg.ranker.get("ranker_files"):  # several checkpoints, each read from RANKER_DIR (and worktree OUT/isomer_rank/ranker) or the directory `ranker` names
            from pipeline.isomer_rank.scorers import checkpoint_folder, resolve_ranker_checkpoint
            folder = checkpoint_folder(ranker)
            if isinstance(ranker, (str, Path)) and not Path(ranker).is_dir():  # one checkpoint's file, or a directory that is not there: not ignored
                missing.append(f"the ranker's checkpoints: the set names several ({', '.join(cfg.ranker['ranker_files'])}), and --ranker (ranker= in code) "
                               f"then names the directory that holds them; {ranker} is not a directory (leave it out to read {folder})")
            for name in cfg.ranker["ranker_files"]:
                resolved_p = resolve_ranker_checkpoint(name, folder)
                if not resolved_p.exists():
                    missing.append(f"the ranker's checkpoint {resolved_p} (pipeline/isomer_rank/contrastive.py install --name {name})")
        else:
            path = getattr(ranker, "path", ranker)
            if path is not None and not getattr(ranker, "sha256", None) and not Path(path).exists():
                missing.append(f"the ranker's checkpoint {path} (pipeline/isomer_rank/contrastive.py install)")
    if {"frag", "loss", "ana", "emb", "np", "np_annotated", "np_pubchem_only"} & set(cfg.scorers):
        from pipeline.isomer_rank import fingerprint
        if not (fingerprint.available() if rdkit is None else rdkit):
            missing.append("RDKit (the fragments and analogues, natural-product-likeness)")
    if "glacier" in cfg.scorers:
        from pipeline.glacier import CHECKPOINT
        from pipeline.isomer_rank import simulated
        pos_routed_ready = (
            (glacier_pos_checkpoint is not None and Path(glacier_pos_checkpoint).is_file())
            or bool(glacier_pos_simulations)
        )
        neg_routed_ready = (
            (glacier_neg_checkpoint is not None and Path(glacier_neg_checkpoint).is_file())
            or bool(glacier_neg_simulations)
        )
        both_routed = pos_routed_ready and neg_routed_ready
        if not (both_routed or iceberg_replace):
            path = Path(glacier) if glacier is not None else CHECKPOINT
            stores = simulated.default_stores() if simulations is None else list(simulations)
            cache = simulated.default_cache() if simulation_cache is None else (None if simulation_cache is False else Path(simulation_cache))
            if not path.exists() and not stores and not (cache is not None and Path(cache).is_dir()):
                missing.append(f"GLACIER's checkpoint {path} (pipeline/glacier/bulk.py install), or stores of its simulations (--simulations)")
    if "npobt" in cfg.scorers:  # checked before the long scorers run, not when the prior reads it
        from pipeline.isomer_rank import annotation_kind
        table = Path(obtainable) if obtainable is not None else annotation_kind.default_table()
        if not table.is_file():
            missing.append(f"npobt's table of keys {table} (pipeline/results/isomer_rank/scripts/coconut_fields.py obtainable-table; "
                           "name it with --obtainable, or obtainable= in code)")
    return missing


def refuse_missing(cfg: Configuration, missing: list[str]) -> None:
    if missing:
        raise RuntimeError(f"the set of weights {cfg.name!r} needs what this run does not have: {'; '.join(dict.fromkeys(missing))}. "
                           f"Install it, or run the set that needs no spectrum model: --weights {FORMULA_ONLY}")


def no_cosine_rule(cfg: Configuration, without: np.ndarray, cos: np.ndarray, mol: np.ndarray) -> tuple[Configuration, np.ndarray]:
    """NO_COSINE_RULE: for the molecules `without` a ranker cosine, the formula-only set's a and lambda and b 0, in the
    combiner and the shortlist alike, and their cosine 0 (combine writes their spectral column null)."""
    if not np.asarray(without).any():
        return cfg, cos
    base = resolve(FORMULA_ONLY)
    n_mol = len(without)
    a, lam, b = (np.where(without, w0, np.broadcast_to(np.asarray(w, np.float64), n_mol)) for w, w0 in ((cfg.weights["formula"], base["a"]),
                                                                                                        (cfg.lam, base["lambda"]), (cfg.weights["cosine"], 0.0)))
    cos = np.where(without[mol], 0.0, cos)
    return replace(cfg, weights={**cfg.weights, "formula": a, "cosine": b}, lam=lam,
                   shortlist_weights=None if cfg.shortlist_weights is None else {"a": a, "lambda": lam, "b": b}), cos


# ------------------------------------------------------------------------------------------------------ the combiner

def combine(cfg: Configuration, prior: np.ndarray, scores: dict, mol: np.ndarray, without: np.ndarray | None = None) -> tuple[dict, np.ndarray]:
    """The term columns (COLUMNS: each the weighted sum of its scorers, None when none of them is computed) and the
    score, the prior plus the columns (GLACIER's null rows add 0). The spectral column of the molecules `without` a
    ranker cosine is null (no_cosine_rule)."""
    columns = {}
    for name, members in COLUMNS:
        terms = [S.per_row(cfg.weights[k], mol) * scores[k] for k in members if k in cfg.scorers]
        columns[name] = None if not terms else sum(terms[1:], terms[0])
    total = prior
    for x in columns.values():
        if x is not None:
            total = total + np.nan_to_num(x, nan=0.0)
    if without is not None and np.asarray(without).any() and columns["spectral"] is not None:
        columns["spectral"] = np.where(without[mol], np.nan, columns["spectral"])  # written as null: no spectral term
    return columns, total


def order(cfg: Configuration, mol: np.ndarray, total: np.ndarray, formula_rank: np.ndarray, library, cutoff: float,
          short: np.ndarray | None = None, first: np.ndarray | None = None, library_tie_band: float = 0.0,
          library_promotion_guard: str | None = None,
          telemetry_out: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """score.order: the one tie rule, the shortlisted rows first when the set asks for it, and the annotated candidates
    first when the run asks for it (`first`, bool per row: stage.py --annotated-first). When `library_promotion_guard`
    is active, delegates to `library_match.order_with_promotion_guard`."""
    shortlisted = None
    if cfg.shortlisted_first:
        if short is None:
            raise ValueError(f"{cfg.name}: shortlisted candidates first needs a shortlist")
        shortlisted = np.zeros(len(mol), bool)
        shortlisted[short] = True
    if library_promotion_guard not in (None, "none") and library is not None:
        from pipeline.isomer_rank import library_match as _lm
        return _lm.order_with_promotion_guard(
            mol, total, formula_rank, library, cutoff,
            shortlisted=shortlisted, first=first, library_tie_band=library_tie_band,
            library_promotion_guard=library_promotion_guard, telemetry_out=telemetry_out,
        )
    return S.order(mol, total, formula_rank, library, cutoff, shortlisted=shortlisted, first=first, library_tie_band=library_tie_band)
