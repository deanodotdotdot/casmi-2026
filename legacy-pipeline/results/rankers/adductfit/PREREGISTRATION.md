# en-adduct: pre-registration of stage 1 (6 November 2026)

Written and committed before any outcome was computed. The only data read before this commit were the adduct labels
of the query spectra (`describe.json`, step 1 of the brief, no answers) and the candidates' SMILES (an answer-free
structure cache, `build/rankers/adductfit/structures.parquet`). No column has been compared between an answer and its
rivals. Base revision `2b4bbd3`; branch `lab/en-adduct`.

## Hypothesis

A candidate that cannot plausibly form the adducts observed for its molecule (no acidic site for `[M-H]-`, no hydroxyl
for a water loss, no chelating oxygens for a metal adduct, a basic site that would take the proton from `NH4+`) is less
likely to be the answer, and same-formula isomers differ in exactly these groups.

## The scorer

`predict/scorers/adductfit.py` (version 1) defines everything below exactly; its module docstring is the reference
and `tests/test_adductfit.py` checks the rules on 50 probe molecules. In short:

**Groups** (RDKit SMARTS on the candidate's SMILES, counted as unique matches):

| group | SMARTS |
|---|---|
| `carboxylic` | `[CX3](=O)[OX2H1,OX1-]` |
| `sulfo` | `[SX4](=O)(=O)[OX2H1,OX1-]` |
| `phospho` | `[PX4](=O)[OX2H1,OX1-]` |
| `acylsulfonamide` | `[CX3](=O)[NX3H1][SX4](=O)=O` |
| `tetrazole` | `[$([nH]1nnnc1),$([nH]1nncn1)]` |
| `phenol` | `[OX2H1]c` |
| `enol` | `[OX2H1][CX3]=[CX3]` |
| `imide` | `[#6](=[OX1])[#7X3H1][#6](=[OX1])` |
| `sulfonamide_nh` | `[SX4](=O)(=O)[NX3;H1,H2]` |
| `hydroxamic` | `[CX3](=O)[NX3][OX2H1]` |
| `dicarbonyl_ch` | `[#6X3](=O)[CX4;H1,H2][#6X3](=O)` |
| `thiol` | `[SX2H1]` |
| `amine` | `[NX3;+0;!$(N-[!#6;!#1]);!$(N-[#6;!X4])]` |
| `amidine` | `[NX3;+0;!$(N-[#6,#16]=[#8,#16])][CX3]=[NX2;+0;!$(N-[#7,#8]);!$(N-[#6,#16]=[#8,#16])]` |
| `aromatic_n` | `[nX2;+0]` |
| `protonated_n` | `[#7+;!H0]` |
| `anion` | `[#8-,#7-,#16-;!$(*-[#7+,#15+,#16+])]` |
| `amide_n` | `[#7;+0;$([#7]-,:[#6]=[#8,#16])]` |
| `aniline` | `[NX3;+0;$(N-a);!$(N-[#6,#16,#15]=[#7,#8,#16]);!$(N-[#7,#8,#16])]` |
| `imine` | `[CX3]=[NX2;+0]` |
| `n_oxide` | `[#7+;!$([#7+]=O);$([#7+]-[OX1-])]` |
| `sulfoxide` | `[SX3]=[OX1]` |
| `phosphoryl` | `[PX4]=[OX1]` |
| `oh_sp3` | `[OX2H1][CX4]` |
| `cooh_oh` | `[OX2H1][CX3]=O` |
| `oh_activated` | `[OX2H1][CX4;$([CX4](-[#6])(-[#6])-[#6]),$([CX4]-[#6X3]=[#6X3]),$([CX4]-a)]` |
| `donor` | `[#7,#8,#16;!H0]` |

**Derived fields.** `charged` (net formal charge not 0); `pa_class` (3: amine, amidine, aromatic N, protonated N or a
zwitterion's anion, proton affinity >= ~900 kJ/mol; 2: amide N, aniline, imine, N-oxide, sulfoxide, phosphoryl,
~850-900; 1: any other O, N or S; 0: none); `acid_class` (3: carboxylic, sulfo, phospho, acyl sulfonamide, tetrazole;
2: phenol, enol, imide, sulfonamide NH, hydroxamic acid, 1,3-dicarbonyl CH, thiol; 1: any other X-H; 0: none);
`n_leave` (OH on sp3 C plus a neutral COOH's OH); `n_act` (tertiary, allylic or benzylic OH); `n_o`; `o_pairs` (oxygen
pairs 3 or 4 bonds apart); `donors` (O/N/S atoms with H, less the strong acids' acidic atoms); `strong`.

**Capability** per test adduct (levels 0, 1/3, 2/3, 1; all 0 for a charged structure): `[M+H]+` pa_class/3;
`[M+NH4]+` 0 without O or with pa_class 3, 1/3 with pa_class 2, else 1 (>= 2 O) or 2/3 (1 O); `[M+Na]+` and `[M+K]+`
0 without O, 1/3 without a chelating pair, 2/3 with 1-2, 1 with >= 3, less 1/3 with pa_class 3 (floor 0);
`[M-H2O+H]+` water(1) and `[M-2H2O+H]+` water(2), water(k) = 1 if n_leave >= k and n_act >= 1, 2/3 if n_leave >= k,
1/3 if n_leave >= k-1 and n_o >= k, else 0; `[M-H]-` acid_class/3; `[M-H2O-H]-` min(`[M-H]-`, water(1));
`[M+CH2O2-H]-` and `[M+Cl]-` without a strong acid 1 (>= 2 donors), 2/3 (1), 1/3 (0), with one 1/3 (>= 1 donor) or 0.

**Columns** (23; the observed adducts A of a molecule are the distinct test adducts of its spectra):

| column | definition |
|---|---|
| `adductfit_cap_min` | **the primary**: min over A of the capability, "the least plausible ion this candidate has to form" |
| `adductfit_cap_mean` | mean over A |
| `adductfit_cap_<a>` (10) | the capability for a when a is in A, else NaN (`h nh4 h2o_h 2h2o_h na k mh h2o_mh fa cl`) |
| `adductfit_llr` | sum over a in A and the 12 binary FLAGS of the log-likelihood ratio, answer against same-formula rival, among tier-2 molecules observed under a (`rankers/adductfit/likelihood.py`, add-one smoothed); out of fold in stage 1 |
| `adductfit_llr_spec` | `llr` less \|A\| times the pooled table's sum (the adduct-specific part) |
| `<c>_rank`, `<c>_z`, `<c>_gap` (9) | for `cap_min`, `cap_mean`, `llr`, within the candidate's heavy-atom composition group among the molecule's keys |

FLAGS: `acid_strong`, `acid_weak` (acid_class >= 2), `xh` (>= 1), `base_strong` (pa_class 3), `base_mid` (>= 2),
`leave1`, `leave2`, `activated`, `chelate1` (o_pairs >= 1), `chelate3` (>= 3), `donors2`, `charged`.

Higher is more plausible for every column but the ranks (lower is better; read negated).

## Stage 1: what is read and the gate

- **Molecules:** tier 2, class 2, all 3,172 molecules of `build/merge/rerank_t2.parquet` (S4's first 100). The
  measures read the molecules with an answer among the 100 and at least one same-formula rival (the table's
  `composition`), as `rankers/frag2/explore.py`'s `auc_within` does.
- **Likelihood columns out of fold:** each molecule's `llr` and `llr_spec` come from a table fitted on the four other
  folds of the stack's five GroupKFold folds (`build/rankers/hygiene/test_fold{k}.txt` of the input root).
- **First, the discriminating share** of each column: molecules whose answer (the max over its answer rows) differs from
  at least one same-formula rival (two NaN equal), over all 3,172 molecules (the gate's denominator) and over the read
  molecules.
- **auc_within** of each column and of the contrastive ranker's `ranker_score`, with 95 % percentile intervals from
  2,000 bootstrap resamples over molecules (seed 0): overall; by test adduct (molecules with a spectrum under it); one
  distinct adduct against several; query source gnps (`query_lib` starting `gnps`) against the rest.
- **The ranker split:** per (answer, rival) pair, the primary favours the answer, ties, or favours the rival (NaN below
  every value); per class, the per-molecule share of those pairs `ranker_score` orders for the answer (ties half),
  averaged over molecules with such pairs, with its interval. If the ranker is already right wherever the rule is, the
  report says so.
- **Gate (primary only):** `auc_within(adductfit_cap_min) >= 0.53` with the interval's lower limit above 0.5, **and**
  its discriminating share over all 3,172 molecules >= 0.20. Both must hold.
- **If the gate fails:** stop. No stage 2, no tuning of rules or levels, no other column promoted to primary. The
  secondary readings are reported as description only.
- **If the gate passes:** stage 2 is pre-registered in a separate commit before it runs (columns appended to the
  champion's trees, the five paired deltas, the expected board delta; worth a follow-up when the delta at tier-B share
  0.2 is positive with its interval's lower limit >= 0).

The script is `rankers/adductfit/stage1.py`; it writes `stage1.json` and `stage1.md` here and refuses to overwrite them.
