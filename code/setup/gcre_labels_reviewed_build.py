"""Reviewed declared labels (dataset release 0.16.1): test cohort (docs/GCRE_LABELS_REVIEWED_2026-11-18/PROTOCOL.md). No scoring."""
from __future__ import annotations
import hashlib
import json
from collections import Counter, defaultdict
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import indic_completion as base
import gcre_partition_data as pdata

ROOT = pdata.ROOT; OUT = ROOT / 'output/gcre_labels_reviewed_20261118'
EXPORT = ('datasets/reviewed_labels/'
          'gcre_reviewed_groups.parquet')
EXPORT_SHA = '8c28f5faa1934e2c8c9b24f2df7db5d7b1ee37e06f5178ae9422f342fa2d7e3c'
PRIOR = ROOT / 'output/gcre_labels_v22_20261118/cohort.parquet'; PRIOR_SHA = '736cc7618b0a0507cb9742e18b67b97a1804cedc5aabcd1d77fed08d3efc25a5'


def file_sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def main():
    dest = OUT / 'cohort.parquet'
    if dest.exists():
        raise SystemExit('Refusing overwrite')
    assert file_sha(EXPORT) == EXPORT_SHA, 'export changed'; assert file_sha(PRIOR) == PRIOR_SHA
    ex = pd.read_parquet(EXPORT); ex['recipe_id'] = ex['recipe_id'].astype(str); assert ex['recipe_id'].is_unique and len(ex) == 22832
    assert set(ex['group_label']) == set(base.GROUPS)
    rows, items, family, _ = pdata.load_union(); cohort_ids = {str(r['recipe_id']) for r in rows}; assert len(cohort_ids) == 21108
    orig = ex[ex['label_source'] == 'original']; assert set(orig['recipe_id']) == cohort_ids
    paper = {str(r['recipe_id']): r['Cuisine_orig'] for r in rows}; assert all(paper[i] == l for i, l in zip(orig['recipe_id'], orig['group_label'])), 'original labels differ'
    new = ex[ex['label_source'] == 'declared_v2']; groups = dict(zip(new['recipe_id'], new['group_label'])); assert len(groups) == 1724 and not set(groups) & cohort_ids
    prior = set(pd.read_parquet(PRIOR)['recipe_id'].astype(str))
    snap = pdata.SNAPSHOT; cols = ['recipe_id', 'Cuisine_orig', 'SourceSite', 'is_recipe', 'is_reference_derived', 'region_inferred', 'ingredient_src', 'dup_family_id']
    allrows = pq.read_table(snap / 'data/corpus/recipes_structured.parquet', columns=cols).to_pylist()
    ing = defaultdict(set); edges = pq.read_table(snap / 'data/kg/kg_edges.parquet', columns=['head', 'tail'], filters=[('rel', '=', 'has_ingredient')])
    for h, t in zip(edges['head'].to_pylist(), edges['tail'].to_pylist()):
        ing[h].add(t)
    cluster = {str(r['recipe_id']): r['dup_cluster_id'] for r in pq.read_table(pdata.CROSSWALK, columns=['recipe_id', 'dup_cluster_id']).to_pylist() if r['dup_cluster_id'] is not None}

    def keys(r):
        rid = str(r['recipe_id']); k = [('sig', tuple(sorted(ing['recipe::' + rid])))]
        if r['dup_family_id'] is not None:
            k.append(('fam', str(r['dup_family_id'])))
        if rid in cluster:
            k.append(('clu', str(cluster[rid])))
        return k
    byid = {str(r['recipe_id']): r for r in allrows}; cohort_keys = {k for rid in cohort_ids for k in keys(byid[rid])}
    flow = Counter(); cand = []; flow['export_declared_v2'] = len(groups); flow['not_in_snapshot'] = len(set(groups) - set(byid))
    for r in allrows:
        rid = str(r['recipe_id']); g = groups.get(rid)
        if not g:
            continue
        if r['is_recipe'] is not True or r['is_reference_derived'] is True or r['ingredient_src'] == 'title_evidence':
            flow['dropped_not_eligible_recipe'] += 1; continue
        if len(ing['recipe::' + rid]) < 4:
            flow['dropped_under_4_ingredients'] += 1; continue
        cand.append((r, g))
    flow['candidates'] = len(cand)
    parent = list(range(len(cand)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    seen = {}
    for i, (r, _) in enumerate(cand):
        for k in keys(r):
            if k in seen:
                parent[root(i)] = root(seen[k])
            else:
                seen[k] = i
    bad = {root(i) for i, (r, _) in enumerate(cand) if any(k in cohort_keys for k in keys(r))}
    out = []
    for i, (r, g) in enumerate(cand):
        if root(i) in bad:
            flow['dropped_family_shared_with_cohort'] += 1; continue
        rid = str(r['recipe_id'])
        out.append(dict(recipe_id=rid, site=str(r['SourceSite']), label=g, legacy_cuisine=str(r['Cuisine_orig']), in_earlier_cohort=rid in prior,
                        ingredients=sorted(t.split('::', 1)[1] for t in ing['recipe::' + rid]), family=str(cand[root(i)][0]['recipe_id'])))
    flow['cohort'] = len(out); OUT.mkdir(parents=True, exist_ok=True); pq.write_table(pa.Table.from_pylist(out), dest)
    audit = dict(export_sha256=EXPORT_SHA, flow=dict(flow), families=len({r['family'] for r in out}), sites=len({r['site'] for r in out}),
                 in_earlier_cohort=sum(r['in_earlier_cohort'] for r in out), not_in_earlier_cohort=sum(not r['in_earlier_cohort'] for r in out),
                 earlier_cohort_recipes_absent_from_export=len(prior - set(groups)),
                 by_label=dict(Counter(r['label'] for r in out)), by_label_not_in_earlier=dict(Counter(r['label'] for r in out if not r['in_earlier_cohort'])),
                 by_legacy_cuisine=dict(Counter(r['legacy_cuisine'] for r in out).most_common(15)), by_site=dict(Counter(r['site'] for r in out).most_common(15)),
                 cohort_sha256=file_sha(dest), script_sha256=file_sha(__file__))
    (OUT / 'cohort_audit.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding='utf-8'); print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
