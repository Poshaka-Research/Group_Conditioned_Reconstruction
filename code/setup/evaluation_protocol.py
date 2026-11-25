"""Pair isolation and immutable receipts for the conference experiments."""
import hashlib
import numpy as np


def pair_keys(edge, n_items):
    a = edge.detach().cpu().numpy().astype(np.int64, copy=False)
    return a[0] * int(n_items) + a[1]


def choose_split_unit(edge, n_items, requested='auto'):
    keys = pair_keys(edge, n_items)
    repeated = len(keys) != len(np.unique(keys))
    if requested == 'edge' and repeated:
        raise ValueError('event splitting is invalid for repeated user-food pairs; use pair')
    return ('pair' if repeated else 'edge') if requested == 'auto' else requested


def split_receipt(train, validation, test, n_items, unit, seed):
    parts = {k: np.unique(pair_keys(v, n_items)) for k, v in
             [('train', train), ('validation', validation), ('test', test)]}
    overlap = {a + '_' + b: int(len(np.intersect1d(parts[a], parts[b])))
               for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]}
    if any(overlap.values()):
        raise ValueError('cross-split user-food overlap: %s' % overlap)
    return {'unit': unit, 'seed': seed, 'fractions': [0.6, 0.2, 0.2],
            'distinct_pairs': {k: len(v) for k, v in parts.items()},
            'pair_sha256': {k: hashlib.sha256(v.astype('<i8').tobytes()).hexdigest() for k, v in parts.items()},
            'overlap': overlap, 'scoring_input': 'train only',
            'candidate_exclusion': 'train pairs; validation pairs remain candidates at test',
            'test_relevance': 'all distinct test pairs; none occur in train or validation'}
