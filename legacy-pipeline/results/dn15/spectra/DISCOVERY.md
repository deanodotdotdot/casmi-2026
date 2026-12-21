# Spectrum-supported assembly discovery

Started 2026-11-07 15:07 UTC. This record concerns historical evidence, input audits
and synthetic feasibility, before any arm's comparative DEV read.

The previous 30 graph-edit mechanisms added no hard-proxy reach. Round11 showed
that replacing the old relative budget can lose answers, while the fragment
preselection arm only reordered an already generated list. Preserve the frozen
mass-feasible list and allocate a separate new-product budget. The historical
hard proxy contains synthetic conjugates and hidden siblings; it is not a random
sample of unknown natural products. No answer core or partner is used here.

Read the scout's preliminary and final literature reports and the manager's
updates. The official [MADGEN repository](https://github.com/HassounLab/MADGEN)
and [paper](https://arxiv.org/abs/2501.01950) support conditioning construction on
spectra after retrieving structural context. The
[current FRIGID repository](https://github.com/coleygroup/FRIGID) describes targeted
repair of spectrum-inconsistent regions, and explicitly corrects earlier
formula-informed encoder training. These motivate the family; the implementation
below is a deterministic CPU hypothesis, not a reproduction of either model.
[MIST-CF](https://arxiv.org/abs/2307.08240) motivates retaining ambiguous ion/mass
assignments. [SIRIUS 4](https://doi.org/10.1038/s41592-019-0344-8), verified in the
scout's primary-source audit (the DOI fetch here was blocked), motivates relational
loss constraints rather than independent peak scores. No external data or
checkpoints were downloaded.

Feasibility findings:

- The cleaned query schema supplies peak m/z, intensity, precursor and adduct, with
  no isotope envelope. The adapter passes only those observations. Inference uses
  singly charged, single-molecule spectra, the existing fragment scorer's fixed
  carrier hypotheses and 40-peak feature selection, and hydrogen shifts -1/0/+1.
- RDKit bond-cut dummy atoms preserve the original fragment hydrogen counts.
  Joining dummy neighbours conserves their exact summed mass. Synthetic tests
  reconstruct products from two or three visible donors, reject unconsumed ports,
  validate valence and single-component charge-neutral products, and prove that
  removing spectra removes generation.
- Two observed complementary pieces, a same-spectrum two-edge path, and a
  two-port core observed in multiple distinct spectra are three different
  constraints on construction. None searches a fixed graph-edit product list.
- The initial source audit has 4,901 jobs (4,292 exact/radius plus 609 class1).
  `inputs.json` pins every historical table. Visibility was checked against the
  cleaned library metadata; radius donor masks were independently rechecked for
  every retained donor. Final IDs were used solely to verify exclusions.
- Excluded benchmark keys occur among permitted inference references, including
  class1 references and other tiers. They are not used for fitting: there is no
  global vocabulary, structure-only learning, negative pool or new representation.
- `synthetic_feasibility.json` records bounded CPU timings, not DEV coverage. The
  targeted tests separately demonstrate positive construction for each mechanism.
- Frozen scoring can retain its feature meanings by recording an actual anchor
  derivation: remove the anchor donor's remainder, then attach the specified
  pieces. Secondary fragment donors are audit data, not invented independent
  whole-product provenances. The old model's unknown-operation prior is used.
  Calibration on these larger operations remains uncertain and must be reported.

The expected champion hash drift is preserved. The round10 merge parameter file
still has exactly its historical validation hash, so conditional scoring can use
that file instead of the changed local merge parameters. No shared interface
change is needed for the research run.
