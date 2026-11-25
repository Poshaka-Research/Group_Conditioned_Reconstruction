"""Family-disjoint duplicate-union recipe partitions for a given outer seed; no model fitting.

Mirrors ``learned_fusion_experiment.prepare`` with the duplicate-union family
definition used by the 28 October 2026 corrected refit, but takes the outer seed
as an argument so that several independent-seed partitions can be evaluated.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import indic_completion as base
from gcre_refresh_families import merge_duplicate_families

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / '.local/gcre-data-20261028-r2'
CROSSWALK = ROOT / 'output/gcre_refresh_20261028/duplicate_union_gcre/duplicate_crosswalk_v1.parquet'
EXPECTED = {
    'data/corpus/recipes_structured.parquet': 'ccc5f9fb1062345083718cc24b93edf8c3e05ea3da7127d757782aff39d96f6a',
    'data/kg/kg_edges.parquet': '8f5076e9d00fc6f5ba3566a88c122c5c55d335d933ddc31dfa94e516ab9b00e5',
}
CW_SHA = 'b1e3abb7e33baf08d162566188f6bbb2cf8e4a8416c55282513a62e372c94f7a'
SEEDS = (12093021, 12093022, 12093023, 12093024, 12093025)
_CACHE: dict = {}


class SupportGateError(ValueError):
    def __init__(self, audit: dict):
        super().__init__('Prespecified >=30 per-cuisine outer support gate failed')
        self.audit = audit


def _bindings() -> dict[str, str]:
    bindings = {str(SNAPSHOT / rel): h for rel, h in EXPECTED.items()}
    bindings[str(CROSSWALK)] = CW_SHA
    return bindings


def load_union():
    """Load the frozen cohort once per process and attach duplicate-union families."""
    if 'data' not in _CACHE:
        for path, expected in _bindings().items():
            if base.sha(path) != expected:
                raise ValueError('Frozen input hash mismatch: ' + path)
        rows, items, old_family, audit = base.load_data(SNAPSHOT)
        crosswalk = pq.read_table(CROSSWALK, columns=['recipe_id', 'dup_cluster_id']).to_pylist()
        family = merge_duplicate_families([r['recipe_id'] for r in rows], old_family, crosswalk)
        audit['duplicate_union'] = dict(before=len(set(old_family)), after=len(set(family)),
                                        changed_rows=int((family != old_family).sum()), crosswalk_sha256=CW_SHA)
        _CACHE['data'] = (rows, items, family, audit)
    return _CACHE['data']


def assemble(rows, items, family, seed: int, *, minimum_group: int = 30, support: int = 5):
    """Split families 60/20/20 by hash, learn the vocabulary on training rows only."""
    if not (len(rows) == len(items) == len(family)):
        raise ValueError('Row, ingredient and family lengths differ')
    split = np.array([base.bucket(f, seed) for f in family])
    counts = Counter(i for j, row in enumerate(items) if split[j] == 0 for i in row)
    vocab = sorted(i for i, n in counts.items() if n >= support)
    index = {v: i for i, v in enumerate(vocab)}
    x = np.zeros((len(rows), len(vocab)), np.float32)
    for j, row in enumerate(items):
        x[j, [index[i] for i in row if i in index]] = 1
    keep = x.sum(1) >= 2
    ids = np.array([str(r['recipe_id']) for r in rows])[keep]
    sources = np.array([str(r['SourceSite']) for r in rows])[keep]
    group = np.array([base.GROUPS.index(r['Cuisine_orig']) for r in rows])[keep]
    x = x[keep]; fam = family[keep]; split = split[keep]
    parts = [np.flatnonzero(split == s) for s in range(3)]
    for a, b in ((0, 1), (0, 2), (1, 2)):
        if set(fam[parts[a]]) & set(fam[parts[b]]):
            raise AssertionError('family overlap between outer parts')
    counts_after = {name: {g: int((group[parts[s]] == k).sum()) for k, g in enumerate(base.GROUPS)}
                    for s, name in enumerate(('train', 'validation', 'test'))}
    failures = [f'{name}/{g}={n}' for name, groups in counts_after.items() for g, n in groups.items() if n < minimum_group]
    audit = dict(split_seed=int(seed),
                 split_rule='duplicate-union families; SHA-256 "seed|family": <0.6 train, <0.8 validation, else test',
                 counts_after_vocabulary=counts_after, vocabulary_size=len(vocab),
                 excluded_under_two=int((~keep).sum()), families_per_part=[int(len(set(fam[p]))) for p in parts],
                 recipe_ids=ids.tolist(), source_sites=sources.tolist(), split_labels=split.tolist(),
                 family_ids=[str(f) for f in fam],
                 gate=dict(passed=not failures, minimum_per_cuisine=minimum_group, failures=failures),
                 scope='Metadata/ingredient support only; no target masks or outcome metrics')
    if failures:
        raise SupportGateError(audit)
    return x, group, fam, parts, vocab, audit


def prepare(seed: int):
    rows, items, family, legacy = load_union()
    x, group, fam, parts, vocab, audit = assemble(rows, items, family, seed)
    audit.update(input_sha256=_bindings(), legacy_data_audit=legacy)
    return x, group, fam, parts, vocab, audit


def main() -> None:
    """Write the metadata-only preflight for the frozen seed list."""
    out = ROOT / 'docs/GCRE_PARTITIONS_2026-11-15'
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'PREFLIGHT.json'
    if path.exists():
        raise SystemExit('Refusing existing preflight receipt')
    record = dict(source_sha256=base.sha(Path(__file__)), input_sha256=_bindings(), seeds={})
    lines = ['# Partition preflight (metadata only)', '',
             'No model fitting, target-mask generation or held-out performance inspection occurred.', '',
             '| Seed | Train | Validation | Test | Test families | Vocabulary | Min train cuisine | Min validation cuisine | Min test cuisine | Gate |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for seed in SEEDS:
        try:
            *_, parts, vocab, audit = prepare(seed)
        except SupportGateError as exc:
            audit = exc.audit; parts = None
        c = audit['counts_after_vocabulary']
        record['seeds'][str(seed)] = {k: audit[k] for k in ('counts_after_vocabulary', 'vocabulary_size',
                                                           'excluded_under_two', 'families_per_part', 'gate')}
        lines.append(f"| {seed} | {sum(c['train'].values())} | {sum(c['validation'].values())} | {sum(c['test'].values())} | "
                     f"{audit['families_per_part'][2]} | {audit['vocabulary_size']} | {min(c['train'].values())} | "
                     f"{min(c['validation'].values())} | {min(c['test'].values())} | {'PASS' if audit['gate']['passed'] else 'FAIL'} |")
    path.write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')
    (out / 'PREFLIGHT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
