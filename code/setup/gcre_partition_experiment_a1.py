"""Amendment-1 wrapper: unchanged partition runner with inner-validation floor 15.

See docs/GCRE_PARTITIONS_2026-11-15/PROTOCOL_AMENDMENT_1.md. Only the support
floor differs from gcre_partition_experiment; no scientific code is changed.
"""
from __future__ import annotations
import numpy as np
import gcre_partition_experiment as pexp

AMENDMENT = 'docs/GCRE_PARTITIONS_2026-11-15/PROTOCOL_AMENDMENT_1.md'
SEEDS = (12093021, 12093023, 12093024)
FLOORS = (('fit', 30), ('held', 30), ('validation', 15))


def check_inner_support(prepared, floors=FLOORS) -> list[dict]:
    x, g, fam, parts, vocab, audit = prepared
    run = pexp.run; train = parts[0]
    fold = np.array([int(run.hash_fraction(f, 12093000) * 3) for f in fam[train]])
    reports = []
    for j in range(3):
        held = train[fold == j]; remain = train[fold != j]
        internal = np.array([run.hash_fraction(fam[i], 12095000 + j) < .1 for i in remain])
        counts = {k: np.bincount(g[ids], minlength=10).tolist() for k, ids in
                  [('fit', remain[~internal]), ('validation', remain[internal]), ('held', held)]}
        for key, floor in floors:
            if min(counts[key]) < floor:
                raise ValueError(f'Inner support failure fold{j}/{key}: {counts[key]}')
        reports.append(dict(fold=j, counts=counts))
    return reports


def main() -> None:
    import sys
    seed = int(sys.argv[sys.argv.index('--seed') + 1])
    if seed not in SEEDS:
        raise SystemExit('Amendment 1 applies only to seeds ' + str(SEEDS))
    if not (pexp.ROOT / AMENDMENT).is_file():
        raise SystemExit('Amendment file required')
    pexp.experiment.check_inner_support = check_inner_support
    pexp.SOURCES = pexp.SOURCES + ['setup/gcre_partition_experiment_a1.py', AMENDMENT]
    save = pexp.run.save

    def save_with_amendment(path, value):
        if path.name == 'receipt.json' and isinstance(value, dict) and 'arm' in value and 'seed' in value:
            value.setdefault('amendment', 1)
            value.setdefault('inner_validation_floor', 15)
        return save(path, value)
    pexp.run.save = save_with_amendment
    pexp.main()


if __name__ == '__main__':
    main()
