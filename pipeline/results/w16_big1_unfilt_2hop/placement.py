"""Isolated placement design, deliberately not wired into the live specialist.

Both sides must be scored on the same checkpoint and scale before calling this.
The immutable first entry enforces H_top1 == 0 for unpromoted in-DB answers.
"""
import math


def eligible(*,promoted,spectral_margin):
    return not promoted and float(spectral_margin)<.5


def comparable_score(spectral_score,formula_llr,formula_weight):
    if formula_weight<0 or not all(math.isfinite(float(x)) for x in (spectral_score,formula_llr,formula_weight)):
        raise ValueError('finite same-scale scores and nonnegative formula weight required')
    return float(spectral_score)+float(formula_weight)*float(formula_llr)


def surviving_known_top1(base_keys,deleted_keys):
    deleted=set(deleted_keys)
    return next((k for k in base_keys if k not in deleted),None)


def isolated_insert(base_keys,new_keys,*,promoted,spectral_margin,admitted=False):
    """Merge only after a dedicated admission head has approved the isolated pool.

    Admission defaults OFF. The original first row remains fixed. No generator
    rows are passed to, or used to recalculate, the active one-hop specialist.
    """
    base=list(base_keys)
    if not admitted or not eligible(promoted=promoted,spectral_margin=spectral_margin) or not base:
        return base
    seen=set(base)
    extra=[]
    for k in new_keys:
        if k not in seen:
            seen.add(k)
            extra.append(k)
    return base[:1]+extra[:1]+base[1:]
