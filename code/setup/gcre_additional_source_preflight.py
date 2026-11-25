"""Outcome-free greedy publisher-panel selection and support preflight."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import gcre_source_data as original
from gcre_refresh_families import merge_duplicate_families

ROOT = original.ROOT
SEED = 20261029
FOLDER = ROOT / 'docs/GCRE_ADDITIONAL_SOURCE_2026-10-29'
FROZEN = FOLDER / 'SOURCE_SELECTION.json'


def select_panel(rows):
    counts = defaultdict(Counter)
    for row in rows:
        counts[row['SourceSite']][row['Cuisine_orig']] += 1
    available = set(counts) - {'archanaskitchen'}
    deficits = {g: 30 for g in original.base.GROUPS}
    steps = []
    selected = []
    while any(deficits.values()):
        scored = [(sum(min(deficits[g], counts[s][g]) for g in deficits),
                   sum(counts[s].values()), s) for s in available]
        if not scored:
            raise ValueError('Insufficient source support')
        gain, size, source = min(scored, key=lambda v: (-v[0], v[1], v[2]))
        if gain == 0:
            raise ValueError('No source reduces remaining support deficit')
        selected.append(source)
        available.remove(source)
        before = dict(deficits)
        deficits = {g: max(0, deficits[g]-counts[source][g]) for g in deficits}
        steps.append(dict(source=source, capped_deficit_gain=gain, total_recipes=size,
                          cuisine_counts=dict(counts[source]), before=before, after=dict(deficits)))
    return dict(selected_sources=selected, excluded_from_selection=['archanaskitchen'],
        criterion='greedy maximum sum min(deficit,count); then fewest total eligible recipes; then lexical source',
        target_per_cuisine=30, steps=steps,
        panel_counts={g: sum(counts[s][g] for s in selected) for g in deficits},
        source_cuisine_counts={s: dict(c) for s, c in sorted(counts.items())})


def load():
    receipt = json.loads(original.RECEIPT.read_text())
    if receipt['status'] != 'complete' or receipt['inputs'] != original.EXPECTED or receipt['crosswalk_sha256'] != original.CW_SHA:
        raise ValueError('Frozen receipt mismatch')
    bindings = {str(original.SNAPSHOT/rel): h for rel, h in original.EXPECTED.items()}
    bindings[str(original.CROSSWALK)] = original.CW_SHA
    for path, h in bindings.items():
        if original.base.sha(path) != h:
            raise ValueError('Frozen input mismatch: '+path)
    rows, items, fam, audit = original.base.load_data(original.SNAPSHOT)
    crosswalk = pq.read_table(original.CROSSWALK, columns=['recipe_id', 'dup_cluster_id']).to_pylist()
    fam = merge_duplicate_families([r['recipe_id'] for r in rows], fam, crosswalk)
    return rows, items, fam, audit, bindings


def inner_support(groups, families, train):
    fold = np.array([int(original.hash_fraction(f, 12093000)*3) for f in families[train]])
    reports, failures = [], []
    for j in range(3):
        held, remain = train[fold == j], train[fold != j]
        internal = np.array([original.hash_fraction(families[i], 12095000+j) < .1 for i in remain])
        counts = {key: np.bincount(groups[indices], minlength=10).tolist()
                  for key, indices in [('fit', remain[~internal]), ('validation', remain[internal]), ('held', held)]}
        for key, floor in [('fit', 30), ('validation', 20), ('held', 30)]:
            failures += [f'fold{j}/{key}/{original.base.GROUPS[g]}={n}<{floor}'
                         for g, n in enumerate(counts[key]) if n < floor]
        reports.append(dict(fold=j, counts=counts))
    return reports, failures


def _prepare(loaded, selection):
    rows, items, fam, legacy, bindings = loaded
    panel = set(selection['selected_sources'])
    # Reuse the unchanged split/vocabulary implementation with a temporary binary
    # source representation; restore the actual publisher labels in the audit.
    binary_rows = [dict(r, SourceSite=original.SOURCE if r['SourceSite'] in panel else '__development__') for r in rows]
    actual = {str(r['recipe_id']): r['SourceSite'] for r in rows}
    try:
        result = original.assemble(binary_rows, items, fam)
    except original.SupportGateError as exc:
        audit = exc.audit
        result = None
    else:
        audit = result[-1]
    audit.update(source_holdout=selection['selected_sources'],
        source_sites=[actual[i] for i in audit['recipe_ids']], input_sha256=bindings,
        legacy_data_audit=legacy, selection_sha256=original.base.sha(FROZEN),
        actual_source_note='Publisher labels, not verified independent sources; panel difficulty can differ from archanaskitchen')
    if result is not None:
        reports, failures = inner_support(result[1], result[2], result[3][0])
        audit['inner_support'] = reports
        audit['gate']['inner_failures'] = failures
        audit['gate']['passed'] = audit['gate']['passed'] and not failures
    for path, h in bindings.items():
        if original.base.sha(path) != h:
            raise ValueError('Frozen input changed: '+path)
    if not audit['gate']['passed']:
        raise original.SupportGateError(audit)
    return result


def prepare():
    loaded = load()
    frozen = json.loads(FROZEN.read_text())
    computed = select_panel(loaded[0])
    if computed != frozen['selection']:
        raise ValueError('Frozen metadata-only panel selection changed')
    if frozen['input_sha256'] != loaded[-1]:
        raise ValueError('Selection input hashes changed')
    if frozen['source_sha256'] != original.base.sha(Path(__file__)):
        raise ValueError('Panel preparation source changed after freeze')
    return _prepare(loaded, computed)


def main():
    if FROZEN.exists() or (FOLDER/'PREFLIGHT.json').exists():
        raise SystemExit('Refusing existing panel/preflight; preserve frozen selection')
    FOLDER.mkdir(parents=True, exist_ok=True)
    loaded = load()
    selection = select_panel(loaded[0])
    # Freeze panel before catalog/support projection, never after model outcomes.
    FROZEN.write_text(json.dumps(dict(selection=selection, input_sha256=loaded[-1],
        source_sha256=original.base.sha(Path(__file__))), indent=2), encoding='utf-8')
    try:
        *_, audit = _prepare(loaded, selection)
    except original.SupportGateError as exc:
        audit = exc.audit
    audit['source_sha256'] = original.base.sha(Path(__file__))
    (FOLDER/'PREFLIGHT.json').write_text(json.dumps(audit, indent=2, allow_nan=False), encoding='utf-8')
    lines = ['# Additional publisher-panel preflight', '',
        'Panel selected solely from eligible cuisine/source metadata; archanaskitchen excluded from selection. '
        'The greedy rule maximizes capped cuisine deficit reduction to 30 each, then minimizes total recipes, then chooses lexically. '
        'No predictions, target masks or ranking outcomes were inspected. Selection was frozen before support projection.', '',
        'Selected publisher labels: '+', '.join('`'+s+'`' for s in selection['selected_sources'])+'.', '',
        '| Cuisine | Train | Validation | Test panel |', '|---|---:|---:|---:|']
    for g in original.base.GROUPS:
        c = audit['counts_after_vocabulary']
        lines.append(f"| {g} | {c['train'][g]} | {c['validation'][g]} | {c['test'][g]} |")
    lines += ['', f"Overall support gate: **{'PASS' if audit['gate']['passed'] else 'FAIL'}**. "
        'Outer minimum30 per cuisine; inner fit/held minimum30 and inner validation minimum20 per cuisine.',
        f"Vocabulary: {audit['vocabulary_size']}; purged other-source recipes: {len(audit['purged_recipe_ids'])}; "
        f"excluded under two projected ingredients: {len(audit['excluded_under_two_recipe_ids'])}.", '',
        'All non-test duplicate-union families touching panel test were purged; other families use seed20261029 '
        'and hash fraction<0.2 for validation. Vocabulary support>=5 is training-only. '
        'Inner fold salts match the original source protocol. Archanaskitchen may occur in development data; it is not a panel test source.', '',
        'These are publisher labels, not certified independent sources. Panel composition and recipe difficulty differ from the first held-source experiment; '
        'a future comparison cannot attribute performance differences solely to sources. No model fitting was performed. '
        'The frozen selection and preflight JSON preserve all source-count decisions, split mappings and gates.']
    if not audit['gate']['passed']:
        lines += ['', 'Do not fit. Failures: '+', '.join(audit['gate']['failures']+audit['gate'].get('inner_failures', []))]
    (FOLDER/'PREFLIGHT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps(dict(selected_sources=selection['selected_sources'], panel_counts=selection['panel_counts'],
        gate=audit['gate'], inner_support=audit.get('inner_support'), counts=audit['counts_after_vocabulary']), indent=2))


if __name__ == '__main__':
    main()
