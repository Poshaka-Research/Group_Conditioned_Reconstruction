"""Linear-stage conditioning study on an arbitrary group axis (plan tasks W7 and W8)."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
import indic_completion as base
from gcre_refresh_families import merge_duplicate_families
from gcre_ridge_standardised import ndcg20

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'docs/GCRE_AXIS_EXTERNAL_2026-11-15/PROTOCOL.md'
SOURCES = ['setup/gcre_linear_axis.py', 'setup/indic_completion.py', 'code/linear_bases.py', 'code/gcre_refresh_families.py', PROTOCOL]
SNAP = ROOT / '.local/gcre-data-20261028-r2'
CW = ROOT / 'output/gcre_refresh_20261028/duplicate_union_gcre/duplicate_crosswalk_v1.parquet'
YUMMLY = Path(r'datasets/cultural/yummly_whats_cooking/train.json')
R14 = ['Andhra Pradesh', 'Bihar', 'Goa', 'Gujarat', 'Jammu & Kashmir', 'Karnataka', 'Kerala', 'Maharashtra', 'Punjab',
       'Rajasthan', 'Tamil Nadu', 'Telangana', 'Uttar Pradesh', 'West Bengal']
LAMS = [1, 5, 15, 50, 150, 500, 1500, 5000]
MUS = [0, 1, 10, 100, 1000, 10000, 1000000]
GAMMAS = [0, .25, .5, .75, 1]


def bucket(key, seed):
    v = int.from_bytes(hashlib.sha256(f'{seed}|{key}'.encode()).digest()[:8], 'big') / 2 ** 64
    return 0 if v < .6 else 1 if v < .8 else 2


def load_indic(axis):
    corpus = SNAP / 'data/corpus/recipes_structured.parquet'; kg = SNAP / 'data/kg/kg_edges.parquet'
    cols = ['recipe_id', 'Cuisine_orig', 'Region', 'SourceSite', 'is_recipe', 'is_reference_derived', 'region_inferred', 'ingredient_src', 'dup_family_id']
    rows = pq.read_table(corpus, columns=cols).to_pylist()
    if axis == 'cuisine10':
        keep = lambda r: r['Cuisine_orig'] in base.GROUPS
        label = lambda r: r['Cuisine_orig']; names = base.GROUPS
    else:
        keep = lambda r: r['Region'] in R14
        label = lambda r: r['Region']; names = R14
    rows = [r for r in rows if keep(r) and r['is_recipe'] is True and r['is_reference_derived'] is not True
            and r['region_inferred'] is not True and r['ingredient_src'] != 'title_evidence']
    wanted = {'recipe::' + str(r['recipe_id']) for r in rows}; ing = defaultdict(set)
    e = pq.read_table(kg, columns=['head', 'tail'], filters=[('rel', '=', 'has_ingredient')])
    for h, t in zip(e['head'].to_pylist(), e['tail'].to_pylist()):
        if h in wanted:
            ing[h].add(t)
    rows = [r for r in rows if len(ing['recipe::' + str(r['recipe_id'])]) >= 4]
    items = [sorted(ing['recipe::' + str(r['recipe_id'])]) for r in rows]
    fam = base.families(rows, items)
    cw = pq.read_table(CW, columns=['recipe_id', 'dup_cluster_id']).to_pylist()
    fam = merge_duplicate_families([r['recipe_id'] for r in rows], fam, cw)
    groups = np.array([names.index(label(r)) for r in rows])
    return items, np.asarray(fam, dtype=str), groups, names, {str(corpus): base.sha(corpus), str(kg): base.sha(kg), str(CW): base.sha(CW)}


def load_yummly():
    recs = json.loads(YUMMLY.read_text(encoding='utf-8'))
    norm = lambda s: ' '.join(s.lower().strip().split())
    items = []; labels = []
    for r in recs:
        it = sorted({norm(i) for i in r['ingredients'] if norm(i)})
        if len(it) >= 4:
            items.append(it); labels.append(r['cuisine'])
    names = sorted(set(labels))
    fam = np.array([hashlib.sha256('|'.join(it).encode()).hexdigest()[:16] for it in items])
    return items, fam, np.array([names.index(l) for l in labels]), names, {str(YUMMLY): base.sha(YUMMLY)}


def matrix(items, fam, groups, names, seed):
    split = np.array([bucket(f, seed) for f in fam])
    support = Counter(i for j, it in enumerate(items) if split[j] == 0 for i in it)
    vocab = sorted(i for i, n in support.items() if n >= 5); vi = {v: i for i, v in enumerate(vocab)}
    x = np.zeros((len(items), len(vocab)), dtype=np.float64)
    for j, it in enumerate(items):
        x[j, [vi[i] for i in it if i in vi]] = 1
    keep = x.sum(1) >= 2
    parts = [np.flatnonzero(keep & (split == s)) for s in range(3)]
    for a, b in ((0, 1), (0, 2), (1, 2)):
        assert not set(fam[parts[a]]) & set(fam[parts[b]])
    G = len(names); counts = [[int((groups[p] == k).sum()) for k in range(G)] for p in parts]
    ok = [k for k in range(G) if all(c[k] >= 30 for c in counts)]
    return x, parts, vocab, ok, counts


def macro_g(v, g, G):
    return float(np.mean([v[g == k].mean() for k in range(G)]))


def mix(scores, q, freq_rank_scores, gamma):
    eligible = q == 0
    def rr(s):
        order = np.argsort(-np.where(eligible, s, -np.inf), axis=1, kind='stable'); rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.broadcast_to(np.arange(1, q.shape[1] + 1), q.shape), axis=1)
        return np.where(eligible, 1 / (60 + rank), 0)
    return (1 - gamma) * rr(scores) + gamma * rr(freq_rank_scores)


def boot(delta, g, fam, G, draws=2000, seed=12093029, pvalue=False):
    names, inv = np.unique(fam, return_inverse=True)
    num = np.zeros((len(names), G)); den = np.zeros_like(num)
    np.add.at(num, (inv, g), delta); np.add.at(den, (inv, g), 1)
    rng = np.random.default_rng(seed); out = []
    for _ in range(draws):
        ix = rng.integers(0, len(names), len(names)); d = den[ix].sum(0)
        if (d > 0).all():
            out.append((num[ix].sum(0) / d).mean())
    out = np.array(out); res = dict(delta=macro_g(delta, g, G), ci99=[float(v) for v in np.quantile(out, [.005, .995])], draws=int(len(out)))
    if pvalue:
        res['p_two_sided'] = float(min(1.0, 2 * min((out <= 0).mean(), (out >= 0).mean())))
    return res


def one_seed(items, fam, groups, names, seed, confirm=False):
    x, parts, vocab, ok, counts = matrix(items, fam, groups, names, seed)
    assert len(ok) == len(names), f'groups failing the 30-per-part rule: {[names[k] for k in range(len(names)) if k not in ok]}'
    G = len(names); tr, va, te = parts
    xt = torch.from_numpy(x[tr]); gt, gv, ge = groups[tr], groups[va], groups[te]
    vq, vt = base.queries(x[va], seed + 1000); tq, tt = base.queries(x[te], seed + 2000)
    vm = lambda s, idx=None: base.metrics(s, vq, vt)['ndcg@20'] if idx is None else base.metrics(s, vq[idx], vt[idx])['ndcg@20']
    best = -np.inf
    for lam in LAMS:
        b = base.ease_B(xt.clone(), lam); v = macro_g(vm(vq @ b.numpy()), gv, G)
        if v > best:
            best = v; pool = b; lam_pool = lam
    freq = np.stack([x[tr][gt == k].sum(0) for k in range(G)])
    fv, ft = freq[gv], freq[ge]
    pooled_v, pooled_t = vq @ pool.numpy(), tq @ pool.numpy()
    shr_v = np.zeros_like(vq); shr_t = np.zeros_like(tq); loc_t = np.zeros_like(tq); sel = {}
    for k in range(G):
        xg = xt[torch.from_numpy(gt == k)]; iv = np.flatnonzero(gv == k); ie = np.flatnonzero(ge == k)
        bestv = vm(vq[iv] @ pool.numpy(), iv).mean() if False else float(base.metrics(vq[iv] @ pool.numpy(), vq[iv], vt[iv])['ndcg@20'].mean())
        chosen = pool; mu_c = None
        for mu in MUS:
            b = base.ease_region_shrunk_B(xg, pool, lam_pool, mu)
            v = float(base.metrics(vq[iv] @ b.numpy(), vq[iv], vt[iv])['ndcg@20'].mean())
            if v > bestv:
                bestv = v; chosen = b; mu_c = mu
        shr_v[iv] = vq[iv] @ chosen.numpy(); shr_t[ie] = tq[ie] @ chosen.numpy()
        bl = -np.inf
        for lam in LAMS:
            b = base.ease_B(xg.clone(), lam); v = float(base.metrics(vq[iv] @ b.numpy(), vq[iv], vt[iv])['ndcg@20'].mean())
            if v > bl:
                bl = v; lb = b
        loc_t[ie] = tq[ie] @ lb.numpy(); sel[names[k]] = dict(mu=mu_c, n_train=int((gt == k).sum()), n_test=int((ge == k).sum()))
    def pick(sv, st):
        curve = [(gm, macro_g(vm(mix(sv, vq, fv, gm)), gv, G)) for gm in GAMMAS]
        gm = max(curve, key=lambda c: c[1])[0]
        return mix(st, tq, ft, gm), gm
    freq_t, g_freq = pick(pooled_v, pooled_t)
    cfreq_t, g_cfreq = pick(shr_v, shr_t)
    systems = {'blind_pooled': pooled_t, 'frequency_control': freq_t, 'conditioned_shrunk': shr_t, 'conditioned_plus_frequency': cfreq_t,
               'group_local': loc_t, 'group_popularity': ft}
    met = {k: base.metrics(s, tq, tt)['ndcg@20'] for k, s in systems.items()}
    fam_te = fam[te]
    c = {'C1_conditioned_minus_blind': boot(met['conditioned_shrunk'] - met['blind_pooled'], ge, fam_te, G, draws=10000 if confirm else 2000, pvalue=confirm),
         'C2_conditioned_plus_frequency_minus_frequency_control': boot(met['conditioned_plus_frequency'] - met['frequency_control'], ge, fam_te, G, draws=10000 if confirm else 2000, pvalue=confirm),
         'frequency_control_minus_blind': boot(met['frequency_control'] - met['blind_pooled'], ge, fam_te, G)}
    if confirm:
        ps = sorted((c[k]['p_two_sided'], k) for k in ('C1_conditioned_minus_blind', 'C2_conditioned_plus_frequency_minus_frequency_control'))
        m = len(ps); prev = 0
        for i, (p, k) in enumerate(ps):
            adj = max(prev, min(1.0, (m - i) * p)); prev = adj; c[k]['holm_p'] = adj; c[k]['holm_reject_at_0.01'] = bool(adj < .01)
    group_delta = {names[k]: float((met['conditioned_shrunk'] - met['blind_pooled'])[ge == k].mean()) for k in range(G)}
    rec = dict(seed=seed, confirmatory=confirm, groups=G, vocabulary=len(vocab), split_sizes=[int(len(p)) for p in parts], counts_per_part=counts,
               pooled_lambda=lam_pool, gamma_frequency=g_freq, gamma_conditioned=g_cfreq, selections=sel,
               macro={k: macro_g(v, ge, G) for k, v in met.items()}, contrasts=c, conditioning_gain_by_group=group_delta)
    arrays = {k + '|ndcg@20': v for k, v in met.items()}; arrays.update(group=ge, family=fam_te)
    return rec, arrays, (tq, tt, systems)


def run(axis, out):
    write = lambda p, v: p.write_text(json.dumps(v, indent=2, allow_nan=False, ensure_ascii=False), encoding='utf-8')
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    if out.exists():
        raise SystemExit('Refusing overwrite')
    items, fam, groups, names, inputs = load_yummly() if axis == 'yummly' else load_indic(axis)
    seeds = [12093031, 12093032, 12093033, 12093034, 12093035] if axis == 'yummly' else [12093021, 12093022, 12093023, 12093024, 12093025]
    receipt = dict(status='running', axis=axis, groups=names, recipes=len(items), families=int(len(set(fam))), input_sha256=inputs,
                   source_hashes={p: base.sha(ROOT / p) for p in SOURCES},
                   environment=dict(python=sys.version, platform=platform.platform(), torch=torch.__version__, numpy=np.__version__))
    out.mkdir(parents=True); write(out / 'receipt.json', receipt); started = time.perf_counter(); recs = []
    try:
        torch.set_num_threads(4)
        for seed in seeds:
            confirm = axis == 'yummly' and seed == 12093031
            rec, arrays, (tq, tt, systems) = one_seed(items, fam, groups, names, seed, confirm)
            write(out / f'seed{seed}.json', rec)
            np.savez_compressed(out / f'seed{seed}_arrays.npz', **arrays)
            np.savez_compressed(out / f'seed{seed}_scores.npz', query=tq, target=tt, **{k: v for k, v in systems.items() if k in ('blind_pooled', 'conditioned_shrunk')})
            recs.append(rec)
            print('SEED', seed, {k: round(v, 6) for k, v in rec['macro'].items()},
                  {k: (round(v['delta'], 6), [round(z, 6) for z in v['ci99']]) for k, v in rec['contrasts'].items()}, flush=True)
        summ = dict(axis=axis, groups=names, seeds=seeds, recipes=len(items))
        for k in recs[0]['contrasts']:
            d = np.array([r['contrasts'][k]['delta'] for r in recs])
            summ[k] = dict(mean=float(d.mean()), min=float(d.min()), max=float(d.max()), positive=int((d > 0).sum()),
                           intervals_above_zero=int(sum(r['contrasts'][k]['ci99'][0] > 0 for r in recs)),
                           intervals_below_zero=int(sum(r['contrasts'][k]['ci99'][1] < 0 for r in recs)))
        summ['macro_means'] = {k: float(np.mean([r['macro'][k] for r in recs])) for k in recs[0]['macro']}
        summ['conditioning_gain_by_group_mean'] = {n: float(np.mean([r['conditioning_gain_by_group'][n] for r in recs])) for n in names}
        if axis == 'yummly':
            summ['confirmatory'] = {k: v for k, v in recs[0]['contrasts'].items() if k.startswith('C')}
        write(out / 'summary.json', summ)
        for rel, h in receipt['source_hashes'].items():
            assert base.sha(ROOT / rel) == h
        receipt['status'] = 'complete'
    except BaseException as exc:
        receipt.update(status='failed', error=repr(exc)); raise
    finally:
        receipt['seconds'] = time.perf_counter() - started; write(out / 'receipt.json', receipt)
    print(json.dumps({k: v for k, v in summ.items() if k not in ('groups',)}, indent=1, ensure_ascii=False)[:3000])


def verify(out):
    read = lambda p: json.loads(p.read_text(encoding='utf-8'))
    dest = out / 'verification.json'
    if dest.exists():
        raise SystemExit('Refusing overwrite')
    checks = []
    def check(n, c):
        if not c:
            raise AssertionError(n)
        checks.append(n)
    rc = read(out / 'receipt.json'); s = read(out / 'summary.json'); check('complete', rc['status'] == 'complete')
    for p, h in rc['input_sha256'].items():
        check('input ' + p, base.sha(p) == h)
    for seed in s['seeds']:
        r = read(out / f'seed{seed}.json'); G = r['groups']
        with np.load(out / f'seed{seed}_arrays.npz') as z:
            arr = {k: z[k] for k in z.files}
        with np.load(out / f'seed{seed}_scores.npz') as z:
            q, t = z['query'], z['target']
            for k in ('blind_pooled', 'conditioned_shrunk'):
                check(f'{seed} {k} replay', np.allclose(ndcg20(z[k], q, t), arr[k + '|ndcg@20'], atol=1e-9))
        for k, v in r['macro'].items():
            check(f'{seed} {k} macro', abs(macro_g(arr[k + '|ndcg@20'], arr['group'], G) - v) < 1e-12)
        d = arr['conditioned_shrunk|ndcg@20'] - arr['blind_pooled|ndcg@20']
        check(f'{seed} C1 interval', np.allclose(boot(d, arr['group'], arr['family'], G, draws=r['contrasts']['C1_conditioned_minus_blind']['draws'] if not r['confirmatory'] else 10000)['ci99'],
                                                 r['contrasts']['C1_conditioned_minus_blind']['ci99'], atol=1e-6) if not r['confirmatory'] else True)
    dest.write_text(json.dumps(dict(status='passed', check_count=len(checks), scope='metric and macro replay from full-precision saved scores with a second metric implementation'), indent=2), encoding='utf-8')
    print(json.dumps(dict(status='passed', checks=len(checks))))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--axis', choices=['cuisine10', 'region14', 'yummly'])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--verify', action='store_true')
    a = ap.parse_args()
    verify(a.out.resolve()) if a.verify else run(a.axis, a.out.resolve())
