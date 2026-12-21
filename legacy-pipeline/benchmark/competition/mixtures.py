"""Assumed, normalized novelty mixtures; never measured leaderboard scores."""
import math


def weights(values, *, normalize=False):
    out = {str(k): float(v) for k, v in values.items()}
    if not out or any(not math.isfinite(v) or v < 0 for v in out.values()) or sum(out.values()) <= 0:
        raise ValueError('mixture weights must be finite, nonnegative and have positive total')
    total = sum(out.values())
    if not math.isfinite(total):
        raise ValueError('mixture total must be finite')
    if normalize:
        out = {k: v / total for k, v in out.items()}
    elif not math.isclose(total, 1., abs_tol=1e-10, rel_tol=0):
        raise ValueError('mixture weights must sum to one')
    return out


def project(deltas, scenarios):
    result = {}
    for name, scenario in scenarios.items():
        w = weights(scenario)
        if set(w) - set(deltas) or any(not math.isfinite(deltas[k]) for k in w):
            raise ValueError('mixture needs a finite observed delta for every weighted group')
        result[name] = {'assumed_weights': w, 'projected_delta': sum(w[k] * deltas[k] for k in w),
                        'interpretation': 'assumption sensitivity; not a measured competition score'}
    return result


def break_even(class3_gain, class12_delta):
    if not all(math.isfinite(x) for x in (class3_gain, class12_delta)):
        raise ValueError('finite break-even effects required')
    if class3_gain <= 0:
        return {'status': 'no-positive-class3-gain', 'minimum_class3_share': None}
    if class12_delta >= 0:
        return {'status': 'no-offsetting-harm', 'minimum_class3_share': 0.}
    return {'status': 'assumed-two-component-mixture',
            'minimum_class3_share': -class12_delta / (class3_gain - class12_delta),
            'equation': 'p * class3_gain + (1-p) * class12_delta = 0'}


def public_change(before, after, resolution=.03):
    if not all(math.isfinite(x) for x in (before, after, resolution)) or resolution <= 0:
        raise ValueError('invalid board observation')
    d = after - before
    return {'before': before, 'after': after, 'difference': d, 'resolution': resolution,
            'direction': 'unresolved-below-resolution' if abs(d) < resolution else 'sanity-check-only',
            'selection_evidence': False}
