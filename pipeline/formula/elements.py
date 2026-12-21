"""The element tables of the formula stage and its scorer: monoisotopic masses, lowest valences and the element-ratio
bounds of a fragment.

These are the legacy formula scorer's tables (legacy-pipeline/predict/formula.py), copied so that this package imports
nothing from the legacy pipeline; pipeline/tests/test_formula_rank.py checks that the two stay equal.
"""
from __future__ import annotations

# monoisotopic masses (the most common isotope) and the lowest valences of the elements a formula may hold
MASS = {"H": 1.00782503207, "C": 12.0, "N": 14.0030740048, "O": 15.99491461956, "P": 30.97376163, "S": 31.97207100, "F": 18.99840322,
        "Cl": 34.96885268, "Br": 78.9183371, "I": 126.904473, "Si": 27.9769265325, "B": 11.0093054, "Se": 79.9165213, "As": 74.9215965,
        "Na": 22.9897692809, "K": 38.96370668, "Li": 7.01600455, "Ge": 73.9211778, "Te": 129.9062244, "Sn": 119.9021947}
VALENCE = {"H": 1, "C": 4, "Si": 4, "Ge": 4, "Sn": 4, "N": 3, "P": 3, "As": 3, "B": 3, "O": 2, "S": 2, "Se": 2, "Te": 2, "F": 1, "Cl": 1,
           "Br": 1, "I": 1, "Na": 1, "K": 1, "Li": 1}
HALOGENS = ("F", "Cl", "Br", "I")
# element-ratio bounds of a fragment, n_e <= a * C + b (Kind and Fiehn's extended ratios a, loosened by b for small
# fragments; an element without an entry: at most `b` of OTHER)
RATIO = {"N": (4, 1), "O": (3, 4), "P": (2, 1), "S": (3, 1), "F": (6, 3), "Cl": (2, 1), "Br": (2, 1), "I": (2, 1), "Si": (1, 1)}
OTHER = (1, 1)
