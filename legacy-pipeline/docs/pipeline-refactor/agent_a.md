# Agent A: candidate molecule pool research

Record of the research discussion on 8–9 November 2026: the original prompt, clarification questions and replies,
the research answer, and the follow-up terminology discussion. Local links have been made relative to this file.
This is a discussion record; [POLICY.md](../../POLICY.md) remains the repository's policy.

## Original prompt

> Hello Codex I would like to rearchitect our pipeline to start with a larger molecule pool. This entails 1. generating new plausible chemical formulas and structures and 2.
> creating synthethic spectra using a collection of models (I am thinking GLACIER, FIORA, ICEBERG, and CFM-ID-4, since they all take structure as an input and output spectra).
>
> I would like for you to research methods for generating plausible chemical formulas/structures (#1). What can we use to do this? are there pre-existing repos or methodologies we
> can use? What are some reasonable bounds on molecules we can create (these should be based on chemistry and the competition rules). Ask me if you have any questions, I want to make
> sure we are on the same page.

## Clarification questions and user replies

### 1. Offline or query-conditioned generation

**Agent question:**

> Should I prioritize a fixed molecule pool generated offline for later spectrum simulation, or also investigate generating candidates conditioned on each query’s mass/formula/spectrum during inference?

Suggested options:

- Offline pool first; query-conditioned methods as a later extension
- Both approaches equally
- Query-conditioned generation first

**User reply:**

> Offline pool first; query-conditioned methods as a later extension

### 2. New or already-known structures

**Agent question:**

> For this research, should genuinely new structures absent from PubChem/COCONUT be the main target, or should I give equal attention to better coverage of already-known compounds?

Suggested options:

- Prioritize genuinely new natural-product-like structures
- Give new and already-known structures equal attention

**User reply:**

> Give new and already-known structures equal attention

## Research answer

Given your preferences, I recommend an **offline pool combining known compounds, chemically motivated derivatives, and learned natural-product-like structures**. These approaches complement each other: databases supply established chemistry, transformations fill gaps around known families, and generative models explore more distant structures.

One distinction matters: **a new structure does not need a new molecular formula**. Many useful candidates will be previously unlisted arrangements of familiar formulas. I would measure novelty by the competition’s normalized molecular connectivity.

Your repository already records approximately **93 million structures**, including **1.14 million in the biologically enriched tier**. It also contains a generator with 134 chemical transformations. We therefore have substantial foundations to extend. [Pool record](../../results/pool/README.md), [existing generator](../../predict/class3/generate.py).

For **already-known compounds**, I would pursue three improvements:

- **Refresh and reconcile the existing sources.** COCONUT publishes monthly snapshots; LOTUS provides structure–organism–reference relationships. Compare updates against our normalized pool to identify actual additions and corrected structures. [COCONUT downloads](https://steinbeck-lab.github.io/coconut/versions.html), [LOTUS](https://lotus.nprod.net/).
- **Use specialist collections to identify coverage gaps and improve priorities.** NP Atlas contributes microbial chemistry and taxonomy; metabolite and lipid collections can do the same for their respective domains. Much will already overlap PubChem or COCONUT, so the useful outputs are missing structures and better annotations. [NP Atlas](https://www.npatlas.org/download).
- **Distinguish pool membership from simulation coverage.** A compound already present among our 93 million entries can still become newly useful when it receives synthetic spectra. Known natural products without experimental spectra are an obvious first population to simulate.

For **generating additional structures**, these are the methods I would shortlist:

| Method and available implementation | What it produces | Assessment for our pipeline |
|---|---|---|
| **Biotransformation rules:** our existing RDKit generator; [Pickaxe / MINE](https://github.com/tyo-nu/MINE-Database) | Products of oxidation/reduction, methylation, conjugation and other reactions applied to seed compounds | **First priority.** Chemically interpretable, reproducible, and naturally aligned with metabolites. Start with one transformation, then selected two-step combinations. |
| **Family-specific assembly:** RDKit reaction SMARTS and [BRICS](https://rdkit.org/docs/source/rdkit.Chem.BRICS.html) | New combinations of molecular cores, sugars, acyl groups, amines and other building blocks | **First priority alongside transformations.** Particularly suitable for glycosides, conjugated metabolites and related natural-product families. Custom biological attachment rules should guide assembly. |
| **Natural-product-trained language model:** [Natural-Product-Generator](https://github.com/SIBERanalytics/Natural-Product-Generator) | Whole molecular structures sampled from a model trained on COCONUT | **Best directly relevant pretrained starting point.** Training code, weights and a large generated library are available. Its software environment is old, so integration needs some modernization. |
| **Trainable generation framework:** [REINVENT4](https://github.com/MolecularAI/REINVENT4) | Whole molecules, analogues, scaffold decorations and replacements | **Good longer-term framework.** Fine-tune on permitted natural-product structures. Its transfer-learning workflow explicitly supports focusing generation on a supplied chemical corpus. |
| **Training-free local exploration:** [STONED-SELFIES](https://github.com/the-matter-lab/stoned-selfies) | Nearby structures through mutations of SELFIES representations | Useful inexpensive baseline and diversity source. Valid representations alone provide a weak natural-product prior. |
| **Exact formula-to-graph enumeration:** [Surge](https://github.com/structuregenerator/surge), [MAYGEN](https://github.com/MehmetAzizYirik/MAYGEN) | Constitutional isomers satisfying a supplied formula and configured valences | Useful for small or strongly constrained cases. The number of structures becomes prohibitive for broad natural-product coverage, and many enumerated graphs are chemically implausible. |

Pickaxe is an expansion engine: it accepts starting structures, reaction rules and coreactants, and supports filters between generations. We could reuse our independently written rules with it or extend our current implementation. Its bundled reaction-rule sources need their own provenance review. [Pickaxe documentation](https://mine-database.readthedocs.io/en/latest/pickaxe_run.html).

**The existing 67-million-structure library deserves an early evaluation.** Tay and colleagues generated 67,064,204 natural-product-like structures using a COCONUT-trained LSTM. They recovered 37% of their held-out natural products after large-scale sampling—evidence that this approach can recover missing structures, although that random holdout result is not a prediction of competition performance or novel-scaffold coverage. We should normalize and deduplicate the library against our current pool before deciding how much to simulate. [Paper and data links](https://pmc.ncbi.nlm.nih.gov/articles/PMC10199072/).

There is also a concrete gap in our current generator: it skips transformations with effectively unchanged mass. An offline expansion could include **positional isomers and substitutions that preserve the formula**, such as alternative attachment sites. Those distinctions affect connectivity and therefore competition scoring. [Current mass-change restriction](../../predict/class3/generate.py).

For **formula generation**, I would usually generate the structure first and calculate its formula. That guarantees that each retained formula has at least a valid molecular graph behind it.

When explicit formula proposals are useful, we can:

1. Start with formulas observed in permitted natural-product and metabolite collections.
2. Expand them using the elemental changes associated with our reactions.
3. Apply mass, valence and elemental-composition checks.
4. Generate structures through the corresponding chemical transformations or a constrained decoder.

For mass-conditioned enumeration later, the **CDK `MolecularFormulaGenerator`** already enumerates formulas within a mass interval and specified elemental bounds. This solves the formula-enumeration component; it does not solve the much harder structure-generation component. [CDK documentation](https://cdk.github.io/cdk/2.10/docs/api/org/openscience/cdk/formula/MolecularFormulaGenerator.html).

The scale difference is substantial: even **C₁₀H₁₆O has 452,458 constitutional isomers** under the generators’ conventions. MAYGEN explicitly states that it makes no assumptions about chemical stability. This is why I would concentrate enumeration around known chemistry and learned distributions. [Surge](https://structuregenerator.github.io/), [MAYGEN](https://github.com/MehmetAzizYirik/MAYGEN).

The following bounds seem reasonable. I would distinguish published competition constraints from our chosen sampling defaults:

| Dimension | Proposed treatment | Basis |
|---|---|---|
| **Mass** | Build across **150–1,200 Da monoisotopic parent mass**, retaining the existing margin around the stated **157–1,159 Da** test range | Organizer’s published test description; already reflected in our pool configuration |
| **Elements** | Emphasize **C, H, N, O, P, S**; retain **F, Cl, Br, I**. Handle **B, Si, Se** as smaller extensions consistent with our existing pool | A sampling prior for relevant chemistry—not an organizer-imposed element whitelist |
| **Atom counts** | Bound by mass and valid bonding rather than arbitrary fixed limits | For example, the stated 1,159 Da ceiling implies at most 96 carbon atoms; practical counts are lower once other atoms are present |
| **Components and charge** | Prefer single connected organic parent structures; remove spectator counterions. Preserve legitimate permanent charges and zwitterions | Parent-structure consistency; avoid treating sodium adducts as sodium-containing molecular skeletons |
| **Graph validity** | Require successful parsing, sanitization, valid atom/bond assignments, no unresolved attachment points, and agreement between structure and formula | Necessary chemical checks, although insufficient to establish stability |
| **Stereochemistry and tautomers** | Deduplicate using the organizer’s tautomer-normalized InChIKey14 procedure; do not multiply pool entries by stereoisomer | The metric scores connectivity and ignores stereochemical differences |
| **Natural-product plausibility** | Use class, fragment frequencies, elemental ratios and natural-product likeness as priorities or sampling weights | Avoid eliminating unusual but legitimate natural products |
| **Expansion depth** | Begin with one-step transformations and selected two-step combinations; control further expansion by measured additional coverage | An experimental choice to manage combinatorial growth |

The mass range and scope are documented in the repository’s [competition-source notes](../../../other_data.md#3-what-the-competition-tests-and-allows); the [official evaluation page](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/evaluation) confirms the connectivity matching and submission constraints.

For ordinary neutral, closed-shell molecules containing C/H/N/O and halogens, a useful formula check is:

$$
\mathrm{DBE}=1+C+\frac{N-H-X}{2}
$$

Here \(X\) counts halogens. DBE should be a nonnegative integer under those assumptions. Charged species and alternative phosphorus/sulfur valences require appropriate handling. The **Seven Golden Rules** provide a useful framework for formula plausibility, but I would estimate empirical composition preferences from our permitted corpora and treat them cautiously. [Kind and Fiehn](https://pmc.ncbi.nlm.nih.gov/articles/PMC1851972/).

I would **avoid a hard 500 Da cutoff, Lipinski filtering, or a strict synthetic-accessibility threshold**. Our objective is to cover compounds that could occur in the competition, including large glycosides and complex natural products. Likewise, unusual rings or peroxide groups should not be rejected categorically.

Competition eligibility also depends on the **specific data and checkpoint**, not just the software name. NIST-trained models are explicitly prohibited; `ms-pred` supplies separate MassSpecGym-trained ICEBERG and GLACIER weights. Our recorded host rulings allow CFM-ID 4, although that particular forum thread did not render during this check. [Host ruling on NIST](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744470), [available ms-pred weights](https://github.com/coleygroup/ms-pred), [recorded rulings](../../../other_data.md#eligibility).

My proposed first comparison would therefore evaluate three sources independently:

1. **Refreshed known compounds**, with better biological annotations and simulation priorities.
2. **Reaction and family-based expansion**, extending our existing generator to a broad offline seed set and adding unchanged-formula variants.
3. **The published generated library**, followed by our own natural-product-trained generator if it shows useful incremental coverage.

Measure unique structures, formula and scaffold coverage, candidate crowding, and recovery of held-out structures before committing to full simulation. Keep evaluation structures out of generator training and seed sets, so recovery represents generation rather than memorization.

For the later query-conditioned extension, **[FRIGID](https://github.com/coleygroup/FRIGID)** is especially relevant: it combines formula/fingerprint-conditioned generation with ICEBERG-guided refinement. **[DiffMS](https://github.com/coleygroup/DiffMS)** and **[MSNovelist](https://github.com/meowcat/MSNovelist)** are additional established approaches. For this first offline build, I would prioritize the three sources above.

## Follow-up: terminology

### User question

> Pleas expand on this: "One distinction matters: a new structure does not need a new molecular formula. Many useful candidates will be previously unlisted arrangements of familiar formulas. I would measure novelty by the competition’s normalized molecular connectivity."
>
> Just to get on the same page, what language should I be using to describe "structure" here? Is it SMILES structure or what?

### Agent answer

I’d use **“2D molecular structure, represented as a SMILES string.”** “Molecular structure” is the chemical object; **SMILES is a way to write it down**.

The distinction is:

- **Molecular formula:** which elements are present and how many atoms of each.
- **2D molecular structure:** how those atoms are connected, including bond types.
- **SMILES string:** a text representation of that structure. Several different strings can describe the same molecule.

For example:

| Formula | SMILES | Molecule | Relationship |
|---|---|---|---|
| C₂H₆O | `CCO` | Ethanol | One structure |
| C₂H₆O | `OCC` | Ethanol | A different string describing **the same structure** |
| C₂H₆O | `COC` | Dimethyl ether | **A different structure**, with the same formula |

Ethanol and dimethyl ether are **constitutional isomers**: they contain the same atoms, connected differently. They have different chemical properties and can produce different fragmentation spectra.

This gives us three distinct meanings of “new”:

- **New SMILES string:** might simply be another spelling of an existing molecule.
- **New structure:** a different molecular connectivity, potentially sharing a formula with known molecules.
- **New formula:** a different elemental composition. This is not required for a new structure.

For our competition, there is one additional normalization step: the scorer canonicalizes tautomers and compares the first InChIKey block. It therefore treats stereoisomers and recognized tautomer forms as equivalent answers. We should count distinct candidates using that same procedure. [Official matching definition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/evaluation).

A precise description of your proposed work would be:

> **Expand the candidate pool with known and computationally generated 2D molecular structures, stored as SMILES and deduplicated using the competition’s structure-normalization procedure. Then predict spectra for those structures.**

And when discussing novelty, I’d say **“structures absent from our current pool”** or **“structures absent from PubChem”**, depending on the reference. Neither necessarily means a previously unknown molecular formula—or a molecule never discovered by anyone.
