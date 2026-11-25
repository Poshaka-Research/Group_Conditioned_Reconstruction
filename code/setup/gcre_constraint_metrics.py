"""Constraint-consistency rates for top-20 suggestions (descriptive; not a safety evaluation)."""
from __future__ import annotations
import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path
import joblib
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import gcre_partition_data as pdata
import learned_fusion_experiment as run
from gcre_source_control import blind_inputs
from gcre_frequency_control import load_base as load_blind
from gcre_tuned_base_experiment import load_bases as load_conditioned
from learned_recipe_fusion import inputs, rerank_scores

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/gcre_constraints_20261115'
PART = ROOT / 'output/gcre_partitions_20261115'
PROTOCOL = 'docs/GCRE_CONSTRAINTS_2026-11-15/PROTOCOL.md'
LEXICON = Path(r'datasets/scraped_indian_recipes/data/lexicons/allergen_lexicon_v14.py')
TAXONOMY = Path(r'datasets/allergen_taxonomy.py')
LABELS = Path(r'datasets/IndicRecipeNutri-dataset/data/corpus/allergens.parquet')
CORPUS = pdata.SNAPSHOT / 'data/corpus/recipes_structured.parquet'
KG = pdata.SNAPSHOT / 'data/kg/kg_edges.parquet'
SOURCES = ['setup/gcre_constraint_metrics.py', 'setup/gcre_partition_data.py', 'code/learned_recipe_fusion.py', PROTOCOL]
MIN_PRECISION, MIN_RECALL = .95, .80
base = run.screen.base
sha = base.sha
GROUPS = base.GROUPS
save = lambda p, v: p.write_text(json.dumps(v, indent=2, allow_nan=False), encoding='utf-8')
read = lambda p: json.loads(p.read_text(encoding='utf-8'))
display = lambda i: i.split('::', 1)[1].replace('_', ' ').replace('-', ' ')


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def stage_map() -> None:
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    if OUT.exists():
        raise SystemExit('Refusing overwrite')
    OUT.mkdir(parents=True)
    lex = load_module(LEXICON, '_allergen_lexicon'); tax = load_module(TAXONOMY, '_allergen_taxonomy')
    rows, items, family, audit = pdata.load_union()
    ingredients = sorted({i for it in items for i in it})
    classes = {}
    for i in ingredients:
        full = set()
        for c in lex.scan(display(i)):
            full |= set(tax.implies(c))
        classes[i] = sorted(full)
    kg = pq.read_table(KG, columns=['head', 'rel', 'tail'], filters=[('rel', '=', 'is_a')])
    meat = {h for h, t in zip(kg['head'].to_pylist(), kg['tail'].to_pylist()) if t == 'category::meat'} & set(ingredients)
    egg = {i for i in ingredients if 'egg' in classes[i]} | ({'ingredient::egg'} & set(ingredients))
    meat = (meat - egg) | {i for i in ingredients if {'fish', 'shellfish'} & set(classes[i])}
    assert not classes.get('ingredient::pea') and 'peanut' in classes.get('ingredient::peanut', [])
    ids = [int(r['recipe_id']) for r in rows]; idset = set(ids)
    lab = pq.read_table(LABELS, columns=['recipe_id', 'allergen', 'status'])
    status = defaultdict(dict)
    for rid, a, s in zip(lab['recipe_id'].to_pylist(), lab['allergen'].to_pylist(), lab['status'].to_pylist()):
        if rid in idset:
            status[a][rid] = s
    corp = pq.read_table(CORPUS, columns=['recipe_id', 'Diet']).to_pydict()
    diet = {rid: d for rid, d in zip(corp['recipe_id'], corp['Diet']) if rid in idset}
    validation = {}
    for a in sorted(tax.TOKENS):
        members = {i for i in ingredients if a in classes[i]}
        derived = {rid for rid, it in zip(ids, items) if members & set(it)}
        present = {rid for rid, s in status[a].items() if s == 'present'}
        assessed = {rid for rid, s in status[a].items() if s in ('present', 'absent')}
        d = derived & assessed
        tp = len(d & present)
        precision = tp / len(d) if d else None; recall = tp / len(present) if present else None
        validation[a] = dict(ingredients=len(members), recipes_with_mapped_ingredient=len(derived), provider_present=len(present),
                             provider_absent=len(assessed - present), provider_unassessed=len(idset) - len(assessed),
                             precision=precision, recall=recall,
                             included=bool(precision is not None and recall is not None and precision >= MIN_PRECISION and recall >= MIN_RECALL))
    derived = {rid for rid, it in zip(ids, items) if meat & set(it)}
    nonveg = {rid for rid, d in diet.items() if d == 'Non-Vegetarian'}
    tp = len(derived & nonveg)
    veg = {rid for rid, d in diet.items() if d in ('Vegetarian', 'Vegan')}
    validation['MEAT'] = dict(ingredients=len(meat), recipes_with_mapped_ingredient=len(derived), provider_non_vegetarian=len(nonveg),
                              precision=tp / len(derived), recall=tp / len(nonveg),
                              vegetarian_or_vegan_with_meat_ingredient=len(derived & veg), vegetarian_or_vegan=len(veg),
                              egg_ingredients=len(egg),
                              included=bool(tp / len(derived) >= MIN_PRECISION and tp / len(nonveg) >= MIN_RECALL))
    record = dict(status='complete', thresholds=dict(precision=MIN_PRECISION, recall=MIN_RECALL), eligible_recipes=len(ids),
                  ingredients=len(ingredients), ingredient_classes=classes, meat=sorted(meat), egg=sorted(egg),
                  class_members={a: sorted(display(i) for i in ingredients if a in classes[i]) for a in sorted(tax.TOKENS)},
                  validation=validation,
                  hashes=dict(lexicon=sha(LEXICON), taxonomy=sha(TAXONOMY), labels=sha(LABELS), corpus=sha(CORPUS), kg=sha(KG),
                              **{p: sha(ROOT / p) for p in SOURCES}),
                  function='allergen_lexicon_v14.scan + allergen_taxonomy.implies; KG is_a category::meat')
    save(OUT / 'class_map.json', record)
    lines = ['| Class | Ingredients | Recipes with a mapped ingredient | Provider present | Precision | Recall | Included |', '|---|---:|---:|---:|---:|---:|---|']
    for a, v in validation.items():
        f = lambda x: 'n/a' if x is None else f'{x:.4f}'
        lines.append(f"| {a} | {v['ingredients']} | {v['recipes_with_mapped_ingredient']} | {v.get('provider_present', v.get('provider_non_vegetarian'))} | {f(v['precision'])} | {f(v['recall'])} | {'yes' if v['included'] else 'no'} |")
    (OUT / 'class_map_validation.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    print('MEAT:', ', '.join(display(i) for i in sorted(meat)))
    print('EGG:', ', '.join(display(i) for i in sorted(egg)))
    print('veg/vegan recipes with a MEAT ingredient:', validation['MEAT']['vegetarian_or_vegan_with_meat_ingredient'], 'of', validation['MEAT']['vegetarian_or_vegan'])


def top20(scores, query):
    return np.argsort(-np.where(query > 0, -np.inf, scores), axis=1, kind='stable')[:, :20]


def boot(delta, group, family, draws=2000, seed=12093029):
    """Family bootstrap of a micro mean over a fixed population (rates are reported micro)."""
    names, inv = np.unique(family, return_inverse=True)
    num = np.bincount(inv, weights=delta, minlength=len(names)); den = np.bincount(inv, minlength=len(names)).astype(float)
    rng = np.random.default_rng(seed); out = []
    for _ in range(draws):
        ix = rng.integers(0, len(names), len(names)); out.append(num[ix].sum() / den[ix].sum())
    return [float(v) for v in np.quantile(out, [.005, .995])]


def stage_metrics() -> None:
    cm = read(OUT / 'class_map.json')
    if cm['status'] != 'complete':
        raise SystemExit('Map stage incomplete')
    dest = OUT / 'metrics.json'
    if dest.exists():
        raise SystemExit('Refusing overwrite')
    for k, p in (('lexicon', LEXICON), ('taxonomy', TAXONOMY), ('labels', LABELS), ('corpus', CORPUS), ('kg', KG)):
        if sha(p) != cm['hashes'][k]:
            raise ValueError('Input changed since the map stage: ' + k)
    classes = cm['ingredient_classes']; meat = set(cm['meat']); egg = set(cm['egg'])
    included = [a for a, v in cm['validation'].items() if v['included'] and a != 'MEAT']
    diet_ok = cm['validation']['MEAT']['included']
    rows, items, family_all, audit = pdata.load_union()
    full = {str(r['recipe_id']): set(it) for r, it in zip(rows, items)}
    idset = {int(k) for k in full}
    lab = pq.read_table(LABELS, columns=['recipe_id', 'allergen', 'status'])
    absent = defaultdict(set)
    for rid, a, s in zip(lab['recipe_id'].to_pylist(), lab['allergen'].to_pylist(), lab['status'].to_pylist()):
        if s == 'absent' and rid in idset:
            absent[a].add(str(rid))
    corp = pq.read_table(CORPUS, columns=['recipe_id', 'Diet']).to_pydict()
    diet = {str(rid): d for rid, d in zip(corp['recipe_id'], corp['Diet'])}
    torch.set_num_threads(4); per_seed = []
    systems = ('popularity', 'blind_reranker', 'conditioned_constant', 'conditioned_reranker')
    for seed in pdata.SEEDS:
        x, g, fam, parts, vocab, paudit = pdata.prepare(seed); train, val, test = parts
        rids = np.array(paudit['recipe_ids'])[test]
        tq, tt = base.queries(x[test], seed + 2000)
        tops = {}
        tops['popularity'] = top20(np.broadcast_to(x[train].sum(0), tq.shape), tq)
        for arm in ('blind', 'conditioned'):
            learned = PART / f's{seed}/{arm}/learned'
            v = read(PART / f's{seed}/{arm}/partition_verification.json')
            if v['status'] != 'passed':
                raise ValueError('Parent not verified')
            sel = read(learned / 'selections.json')['models']
            with np.load(learned / 'test_arrays.npz', allow_pickle=False) as z:
                saved = {k: z[k].copy() for k in ('constant|ndcg@20', 'reranker|ndcg@20', 'family', 'group')}
            assert np.array_equal(saved['family'], fam[test]) and np.array_equal(saved['group'], g[test])
            if arm == 'blind':
                bases = load_blind(learned, 'full', x.shape[1])
                sc = [run.ease_predict(bases[0], tq, g[test])] + [np.mean([run.screen.predict(m, tq, g[test]) for m in bases[1][a]], axis=0) for a in ('bias', 'conditioned')]
                pack = blind_inputs(sc, tq, g[test], x[train], g[train])
            else:
                bases = load_conditioned(learned, 'full', x.shape[1])
                sc = [run.ease_predict(bases[0], tq, g[test])] + [np.mean([run.screen.predict(m, tq, g[test]) for m in bases[1][a]], axis=0) for a in ('bias', 'conditioned')]
                pack = inputs(sc, tq, g[test], x[train], g[train])
            ranker = joblib.load(learned / 'reranker.joblib')
            rs = rerank_scores(ranker, pack, sel['reranker']['selected']['eta'])
            cs = pack['rr'] @ np.array(sel['constant']['selected']['weights'])
            for name, s in (('reranker', rs), ('constant', cs)):
                replay = base.metrics(s, tq, tt)['ndcg@20']
                if not np.allclose(replay, saved[name + '|ndcg@20'], rtol=0, atol=1e-7):
                    raise ValueError(f'{seed} {arm} {name}: replay does not reproduce the saved NDCG@20 array')
            tops[arm + '_reranker'] = top20(rs, tq)
            if arm == 'conditioned':
                tops['conditioned_constant'] = top20(cs, tq)
        V = len(vocab)
        member = {a: np.array([a in classes[v] for v in vocab]) for a in included}
        animal = np.array([(v in meat) or (v in egg) for v in vocab])
        group = g[test]; famt = fam[test]; rec = dict(seed=seed, test_recipes=int(len(test)), rates={}, replay='saved NDCG@20 arrays reproduced for both arms')

        def rate(mask, flags):
            out = {}
            for s in systems:
                hit = flags[tops[s]].any(1)[mask]
                out[s] = dict(rate=float(hit.mean()), mean_count=float(flags[tops[s]].sum(1)[mask].mean()))
            d = (flags[tops['conditioned_reranker']].any(1).astype(float) - flags[tops['blind_reranker']].any(1).astype(float))[mask]
            out['conditioned_minus_blind'] = dict(delta=float(d.mean()), ci99=boot(d, group[mask], famt[mask]))
            out['population'] = int(mask.sum())
            out['per_cuisine_conditioned_reranker'] = {GROUPS[i]: (float(flags[tops['conditioned_reranker']].any(1)[mask & (group == i)].mean()) if (mask & (group == i)).any() else None) for i in range(10)}
            out['per_cuisine_population'] = {GROUPS[i]: int((mask & (group == i)).sum()) for i in range(10)}
            return out
        for a in included:
            mask = np.array([(r in absent[a]) and not any(a in classes[i] for i in full[r]) for r in rids])
            if mask.sum() >= 30:
                rec['rates'][a] = rate(mask, member[a])
        if diet_ok:
            mask = np.array([diet.get(r) in ('Vegetarian', 'Vegan') and not (full[r] & (meat | egg)) for r in rids])
            rec['rates']['DIET_vegetarian_or_vegan'] = rate(mask, animal)
        per_seed.append(rec); print('SEED', seed, {k: round(v['conditioned_reranker']['rate'], 4) for k, v in rec['rates'].items()}, flush=True)
    summary = {}
    for key in per_seed[0]['rates']:
        if not all(key in p['rates'] for p in per_seed):
            continue
        entry = {'population_mean': float(np.mean([p['rates'][key]['population'] for p in per_seed]))}
        for s in systems:
            v = np.array([p['rates'][key][s]['rate'] for p in per_seed]); entry[s] = dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()))
        d = [p['rates'][key]['conditioned_minus_blind'] for p in per_seed]
        entry['conditioned_minus_blind'] = dict(mean=float(np.mean([e['delta'] for e in d])), intervals_above_zero=int(sum(e['ci99'][0] > 0 for e in d)),
                                                intervals_below_zero=int(sum(e['ci99'][1] < 0 for e in d)), n=len(d))
        summary[key] = entry
    save(dest, dict(status='complete', included_classes=included, diet_included=diet_ok, seeds=list(pdata.SEEDS), per_seed=per_seed, summary=summary,
                    hashes={**cm['hashes'], 'class_map': sha(OUT / 'class_map.json')},
                    scope='Descriptive consistency rates of an unconstrained ranking model; not a safety evaluation; exploratory partitions'))
    lines = ['| Class | Mean population | Popularity | Blind reranker | Conditioned constant | Complete GCRE | GCRE − blind (mean) | Intervals above / below zero |', '|---|---:|---:|---:|---:|---:|---:|---|']
    for key, e in summary.items():
        lines.append(f"| {key} | {e['population_mean']:.0f} | {e['popularity']['mean']:.4f} | {e['blind_reranker']['mean']:.4f} | {e['conditioned_constant']['mean']:.4f} | {e['conditioned_reranker']['mean']:.4f} | {e['conditioned_minus_blind']['mean']:+.4f} | {e['conditioned_minus_blind']['intervals_above_zero']} / {e['conditioned_minus_blind']['intervals_below_zero']} |")
    (OUT / 'metrics.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', choices=['map', 'metrics'], required=True)
    a = ap.parse_args()
    (stage_map if a.stage == 'map' else stage_metrics)()
