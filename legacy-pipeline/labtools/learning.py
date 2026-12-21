"""Optional, portable experiment context; tags describe scope, never scientific validity."""
from .artifacts import read_json

TAG_FIELDS = ('mechanisms', 'populations', 'regimes', 'related', 'prerequisites')
FILTERS = {'mechanism': 'mechanisms', 'population': 'populations', 'regime': 'regimes',
           'related': 'related', 'prerequisite': 'prerequisites'}


def validate(doc):
    if not isinstance(doc, dict) or set(doc) - {*TAG_FIELDS, 'changes'}:
        raise ValueError('learning must be an object with mechanisms/populations/regimes/related/prerequisites/changes')
    result = {}
    for key, value in doc.items():
        if key == 'changes':
            if not isinstance(value, str) or not value.strip():
                raise ValueError('learning changes must be nonempty text')
            result[key] = value.strip()
        else:
            if not isinstance(value, list) or any(not isinstance(v, str) or not v.strip() for v in value):
                raise ValueError(f'learning {key} must be a list of nonempty strings')
            result[key] = sorted(set(v.strip() for v in value))
    return result


def read(path):
    return validate(read_json(path)) if path is not None else {}


def context(record):
    """Final scope takes precedence over the proposed scope; old records have no tags."""
    return record.get('learning', record.get('result', {}).get('learning',
                      record.get('definition', {}).get('learning', {})))


def matches(record, filters):
    learning = context(record)
    return all({v.strip().casefold() for v in wanted} <=
               {v.casefold() for v in learning.get(field, [])}
               for field, wanted in (filters or {}).items() if wanted)
