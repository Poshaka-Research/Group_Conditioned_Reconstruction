"""Execute the frozen, development-only recipe masked-ranking screen."""
import copy
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code'))
import indic_completion as base
from masked_set_ranker import MaskedSetRanker, masked_loss

OUT = ROOT/'logs/masked_ranking_screen_20260912'
ARMS = ('linear', 'set', 'bias', 'conditioned')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def save(name, value):
    (OUT/name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def prepare(rows, items, fam, seed):
    split = np.array([base.bucket(f, seed) for f in fam])
    counts = Counter(i for k, row in enumerate(items) if split[k] == 0 for i in row)
    vocab = sorted(i for i,n in counts.items() if n >= 5)
    index = {v:i for i,v in enumerate(vocab)}
    x = np.zeros((len(rows),len(vocab)), np.float32)
    for k,row in enumerate(items):
        x[k,[index[i] for i in row if i in index]] = 1
    label = np.array([base.GROUPS.index(r['Cuisine_orig']) for r in rows])
    masks = [(split == s) & (x.sum(1) >= 2) for s in range(3)]
    sets = [set(fam[m]) for m in masks]
    assert all(not sets[a]&sets[b] for a,b in ((0,1),(0,2),(1,2)))
    val = base.queries(x[masks[1]], seed+1000)
    test = base.queries(x[masks[2]], seed+2000)
    return x[masks[0]], [label[m] for m in masks], val, test, fam[masks[2]], vocab


def predict(model, query, group):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(torch.as_tensor(query[k:k+512],device=DEVICE),
                         torch.as_tensor(group[k:k+512],device=DEVICE))
                         for k in range(0,len(query),512)]).cpu().numpy()


def fit(train, gt, val, gv, seed, init, arm, lr):
    torch.manual_seed(init)
    model = MaskedSetRanker(train.shape[1], len(base.GROUPS), arm).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    x = torch.as_tensor(train, device=DEVICE)
    g = torch.as_tensor(gt, device=DEVICE)
    generator = torch.Generator(device=DEVICE).manual_seed(seed*10000+init)
    best, stale, curve, state = -np.inf, 0, [], None
    started = time.perf_counter()
    for epoch in range(50):
        model.train()
        order = torch.randperm(len(x),device=DEVICE,generator=generator)
        for ids in order.split(256):
            full = x[ids]
            random = torch.rand(full.shape,device=DEVICE,generator=generator).masked_fill(full==0,2)
            ranks = random.argsort(1).argsort(1)
            query = full*(ranks < (full.sum(1)//2)[:,None])
            target = full-query
            loss = masked_loss(model(query,g[ids]),query,target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        score = base.macro(base.metrics(predict(model,val[0],gv),*val)['ndcg@20'],gv)
        curve.append(score)
        if score > best:
            best, stale = score, 0
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= 8:
            break
    return state, {'best_validation':best,'best_epoch':int(np.argmax(curve)+1),
                   'validation_curve':curve,'epochs':len(curve),
                   'seconds':time.perf_counter()-started,
                   'parameters':sum(p.numel() for p in model.parameters())}


def summarize(met, group):
    return {k:{'macro':base.macro(v,group),'micro':float(v.mean()),
               'groups':{name:float(v[group==i].mean()) for i,name in enumerate(base.GROUPS)}}
            for k,v in met.items()}


def bootstrap(delta, group, family):
    _, inv = np.unique(family,return_inverse=True)
    n = inv.max()+1
    counts = np.zeros((n,len(base.GROUPS)))
    sums = np.zeros_like(counts)
    np.add.at(counts,(inv,group),1)
    np.add.at(sums,(inv,group),delta)
    rng = np.random.default_rng(12092026)
    draws=[]
    for _ in range(2000):
        ids=rng.integers(0,n,n)
        den=counts[ids].sum(0)
        if np.all(den>0): draws.append(np.mean(sums[ids].sum(0)/den))
    return {'delta':base.macro(delta,group),'ci98_333':np.quantile(draws,[.05/6,1-.05/6]).tolist(),
            'draws':len(draws),'scope':'conditional paired family bootstrap; three contrasts per split'}


def main():
    if OUT.exists(): raise SystemExit('Refusing to overwrite existing screen')
    OUT.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    started=time.perf_counter()
    source_paths=['code/masked_set_ranker.py','setup/masked_ranking_screen.py',
                  'setup/indic_completion.py','code/linear_bases.py',
                  'docs/MASKED_RANKING_SCREEN_PROTOCOL_2026-09-12.md']
    receipt={'status':'running','device':DEVICE,'gpu':torch.cuda.get_device_name(0) if DEVICE=='cuda' else None,
             'python':platform.python_version(),'torch':torch.__version__,
             'source_hashes':{p:base.sha(ROOT/p) for p in source_paths},
             'splits':[42,43,44],'initializations':[101,102],'learning_rates':[.001,.0003]}
    save('receipt.json',receipt)
    rows,items,fam,audit=base.load_data(Path('datasets/IndicRecipeNutri-dataset'))
    save('data_audit.json',audit)
    results=[]
    for seed in (42,43,44):
        print('SPLIT',seed,'baseline rerun',flush=True)
        baseline, arrays = base.run(rows,items,fam,seed)
        save(f'baseline_s{seed}.json',baseline)
        train,groups,val,test,testfam,vocab = prepare(rows,items,fam,seed)
        gt,gv,ge=groups
        assert len(vocab)==baseline['vocabulary']
        assert np.array_equal(testfam,arrays['family']) and np.array_equal(ge,arrays['group'])
        selection,states={},{}
        for arm in ARMS:
            configs=[]
            for lr in (.001,.0003):
                runs=[]; weights=[]
                for init in (101,102):
                    state,info=fit(train,gt,val,gv,seed,init,arm,lr)
                    runs.append(info); weights.append(state)
                    print(seed,arm,lr,init,'val',round(info['best_validation'],6),
                          'epochs',info['epochs'],flush=True)
                configs.append({'lr':lr,'runs':runs,'mean_validation':float(np.mean([r['best_validation'] for r in runs]))})
                states[(arm,lr)]=weights
            winner=max(configs,key=lambda r:r['mean_validation'])
            selection[arm]={'selected_lr':winner['lr'],'configs':configs}
        # Commit all choices before any neural test evaluation for this split.
        save(f'selections_s{seed}.json',selection)
        neural={}
        for arm in ARMS:
            init_metrics=[]
            for init,state in zip((101,102),states[(arm,selection[arm]['selected_lr'])]):
                model=MaskedSetRanker(train.shape[1],len(base.GROUPS),arm).to(DEVICE)
                model.load_state_dict(state)
                met=base.metrics(predict(model,test[0],ge),*test)
                init_metrics.append(met)
                for metric,values in met.items(): arrays[f'{arm}_{init}|{metric}']=values
            mean_met={k:np.mean([m[k] for m in init_metrics],axis=0) for k in init_metrics[0]}
            neural[arm]={'mean':summarize(mean_met,ge),'initializations':[summarize(m,ge) for m in init_metrics]}
            for k,v in mean_met.items(): arrays[f'{arm}|{k}']=v
        contrasts={name:bootstrap(arrays[f'{a}|ndcg@20']-arrays[f'{b}|ndcg@20'],ge,testfam)
                   for name,a,b in [('H1_linear_minus_pooled','linear','pooled'),
                                    ('H2_set_minus_linear','set','linear'),
                                    ('H3_conditioned_minus_bias','conditioned','bias')]}
        result={'seed':seed,'neural':neural,'hypotheses':contrasts,'vocabulary':len(vocab)}
        results.append(result)
        np.savez_compressed(OUT/f'arrays_s{seed}.npz',**arrays)
        save(f'results_s{seed}.json',result)
        print('TEST',seed,{a:round(neural[a]['mean']['ndcg@20']['macro'],6) for a in ARMS},flush=True)
    receipt['status']='complete'
    receipt['seconds']=time.perf_counter()-started
    receipt['cuda_peak_allocated_bytes']=torch.cuda.max_memory_allocated() if DEVICE=='cuda' else None
    assert receipt['source_hashes']=={p:base.sha(ROOT/p) for p in source_paths}
    save('results.json',{'runs':results})
    save('receipt.json',receipt)
    print('COMPLETE',receipt['seconds'],flush=True)


if __name__=='__main__': main()
