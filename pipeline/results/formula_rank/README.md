# The formula scorer on the dev sets

The measurements of [`pipeline/formula_rank/`](../../formula_rank/README.md), the scorer of the mass → formula stage's
tables: where the answer's formula ranks among its molecule's formulas, and why. The page is
[`scorer_rank.md`](scorer_rank.md). The scripts read the stage's tables (`build/formula/tier<N>`) and its recall
reading ([`../formula/recall_t<N>.csv`](../formula/README.md)), and write here by default (`--results`).

The records were written before the scorer had its own folder (in `pipeline/results/formula/`, and before that
`results/pool/formula/`), so the paths inside them are the old ones; they are unchanged.

| file | contents |
|---|---|
| [`scorer_rank.md`](scorer_rank.md), `scorer_rank_t*.json`, `scorer_rank_t*.csv`, `scorer_rank_peaks_t*.json`, `scorer_rank_peaks_t*.csv`, `scorer_rank_peaks_w5_t*.*`, `scorer_rank_peaks_pi*_t1.*`, `scorer_rank_peaks_*prior*_t1.*` | the spectrum scorers on the enumerated formulas, the committed one (`legacy-pipeline/predict/formula.py`) and the peak-decomposition one (`pipeline/formula_rank/score.py`, with its default Dalton chance density and, `_w5`, the ±5-tolerance window): where the answer's formula ranks and what a cut would keep (`scripts/scorer_rank.py`; `--window`, `--pi`, `--prior`) |
| `pi_estimate_t*.json`, `pi_compare_t1.json` | PI, the probability that a peak is a fragment of the true formula, estimated from the answers' chance-corrected hit rate on labelled spectra (`scripts/pi_estimate.py`: 0.92 on the test-like slice), and tier 1 under the estimate against the module's 0.6 (`scripts/pi_compare.py`) |
| `prior_sweep_peaks*_t1.json`, `prior_compare_*_t1.json` | a density prior as its own term, `prior` × log(ion count), swept over one run's scores under each chance term (`scorer_rank.py sweep`) and the chosen strength 0.2 paired against the Dalton default (`scripts/prior_compare.py`): the first ten and the test-like slice restored under the window, not first place; a wash at the top under the Dalton |
| `prior_scale_t1.json` | whether the scale of each spectrum's evidence holds the prior back (`scripts/prior_scale.py`, on the same stored scores): the prior's strength scaled by the molecule's peak count ranks no better than one strength, and the best strength per molecule, chosen with the answer known, reaches 51.6 % first under the Dalton against 44.6 % |
| `scorer_speed_t1.json` | the scorer's compiled pass against the stored tier-1 run (`scripts/scorer_speed.py`): the same scores (the last float32 digit of `llr` moves in 18 rows and of `deviation` in 275, of 1,345,926; no rank moves), and the cost of each run by band |
| `mass_sum_check.json` | how a hetero vector's mass depends on the way it is summed (`scripts/mass_sum_check.py`): 252 of 53 million masses differ between the linear algebra library's 32 threads and one, 27 % differ from the plain sum the scorer takes since revision 4, by at most 9.1 × 10⁻¹³ Da |
| `chance_calibration_t*.json`, `window_compare_t*.json` | the chance term q against the observed hit rate of the tables' wrong formulas under six definitions of the ion density (`scripts/chance_calibration.py`): the Dalton is miscalibrated both ways, ±5 tolerances is calibrated in every band; built in, the window ranks the answer worse on both tiers, and `scripts/window_compare.py` reads why: the Dalton density prices the formula's density, which favours the answer |
