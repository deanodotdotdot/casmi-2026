# pc-anatomy

## Hypothesis

Discovery: on the 52 lists the public notebook wins and the 123 we win, P's columns and the notebook's first guesses
locate a mechanism and one candidate.

## Outcome

Diagnosis, with no candidate. P loses the 52 in same-formula contests (40 of 47 leaders).

- **On the 52:** our fragment family favours the answer (0.70 against 0.26), and so does S4's tier-weighted score
  (0.66). Analogue (0.70 against), the raw per-spectrum cosines (0.70 to 0.72) and GLACIER (0.57) favour P's leader.
  Documentation splits: the leader is more documented in 15 lists, less in 13.
- **On the 123:** against the notebook's wrong guess (98 lists), those families reverse. Fragments favour the
  notebook's guess (0.58 against 0.38).
- **The mechanism:** the notebook's picks track our fragment evidence, and P's track spectral similarity. Leaning
  towards the notebook trades the 52 against the 123 (about 33 against 57 head-to-heads).
- **The families that sink the 52 carry the test-like lists:** dropping analogue costs −0.024 on the test-like board
  (results/gap/ablate).
- **The notebook's first guesses:** 596 of 609 are in our pool, and 566 are in P's 300. The public comparison's figure
  of 95 outside our 300 came from a key mismatch; matched by the metric key, the figure is 43.

## Evidence

`results/pc/anatomy/README.md`, `results/pc/anatomy/anatomy.json`, `results/pc/anatomy/candidate.md`;
script `rankers/pc_anatomy/anatomy.py`. P's ranks are checked against its evaluation record on all 609 molecules.

## Revisit when

A signal available at serving time separates the lists where fragment evidence is right from those where spectral
similarity is right. Other triggers:
- the regrouped tables are read for the same contests;
- per-tree-path contributions become available for P's trees;
- the notebook's lists are rerun with models not trained on the dev spectra.

## Completion receipt

Recorded by `lab finish` at commit `0df95225296a89ce40a1bac115e7b66d59f8ddac` (`experiments/pc-anatomy.result.json`).

- `/home/dean/mass-spec-pc-anatomy/results/pc/anatomy/README.md` — SHA256 `79dc5d316670f64d29d70673204317f3e263f239cb56f655b4cf5bdce6b77fbd`
- `/home/dean/mass-spec-pc-anatomy/results/pc/anatomy/anatomy.json` — SHA256 `7fbfbd02ea01711bfd5eb2324a36a3641dbcfc19c9b69b206c820e5003338afd`
- `/home/dean/mass-spec-pc-anatomy/results/pc/anatomy/candidate.md` — SHA256 `02c969af7df1dac5d9846681181beaa765b7ac30e0229c121b2f3b7b0a5d4c08`
- `/home/dean/mass-spec-pc-anatomy/experiments/pc-anatomy.md` — SHA256 `33e694729e721e6d23037b6078ed1e47a7f7219bbf81b8ff6b9ba42aa4da0865`
