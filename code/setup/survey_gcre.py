"""Complete GCRE survey transfer with user-held-out meta training and paired outer splits."""
from pathlib import Path
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,hashlib,json,time,sys,gc
import numpy as np
import torch
import joblib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
import partition_suite as ps
import RCSYS_utils as ru
from linear_bases import _binary_X
from masked_set_ranker import MaskedSetRanker,masked_loss
from learned_recipe_fusion import inputs,WEIGHTS,fit_reranker,rerank_scores
from indic_completion import queries
from survey_gcre_linear import row_space_shrunk
OUT=ROOT/'logs/survey_gcre_20260915'
DEV=torch.device('cuda')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def summary(values,g,G):
    return {k:{'macro':float(np.mean([v[g==j].mean() for j in range(G)])),'micro':float(v.mean()),'groups':[float(v[g==j].mean()) for j in range(G)]} for k,v in values.items()}

class Metric:
    def __init__(self,q,t,g,G):
        self.q=torch.from_numpy(q>0);self.t=torch.from_numpy(t>0);self.n=self.t.sum(1).float();self.g=g;self.G=G
        assert torch.all(self.n>0) and not torch.any(self.q & self.t)
    def values(self,scores):
        s=torch.as_tensor(scores).clone();s[self.q]=ps.NEG
        top=torch.topk(s,20,dim=1).indices;hits=self.t.gather(1,top).float();out={}
        for k in [5,10,20]:
            from ranking_metrics import binary_metrics_from_hits
            m=binary_metrics_from_hits(hits,self.n,k)
            for name in ['ndcg','recall']:out[f'{name}@{k}']=m[name].numpy()
        return out
    def macro(self,scores):
        v=self.values(scores)['ndcg@20'];return float(np.mean([v[self.g==j].mean() for j in range(self.G)]))

def predict_neural(model,q,g):
    model.eval()
    with torch.no_grad():return np.concatenate([model(torch.as_tensor(q[i:i+512],device=DEV),torch.as_tensor(g[i:i+512],device=DEV)).cpu().numpy() for i in range(0,len(q),512)])

def fit_neural(x,g,q,t,vg,G,arm,init,salt,path):
    torch.manual_seed(init);model=MaskedSetRanker(x.shape[1],G,arm).to(DEV)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    tx=torch.as_tensor(x,device=DEV);tg=torch.as_tensor(g,device=DEV)
    gen=torch.Generator(device=DEV).manual_seed(salt*10000+init);metric=Metric(q,t,vg,G)
    best=-np.inf;stale=0;curve=[];started=time.time()
    for epoch in range(100):
        model.train();order=torch.randperm(len(x),device=DEV,generator=gen)
        for ids in order.split(256):
            full=tx[ids];rand=torch.rand(full.shape,device=DEV,generator=gen).masked_fill(full==0,2)
            keep=(full.sum(1)//2).long();width=int(keep.max())
            ids_min=torch.topk(rand,width,dim=1,largest=False).indices
            picked=(torch.arange(width,device=DEV)[None,:]<keep[:,None]).float()
            query=torch.zeros_like(full).scatter_(1,ids_min,picked)
            loss=masked_loss(model(query,tg[ids]),query,full-query)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        value=metric.macro(predict_neural(model,q,vg));curve.append(value)
        if value>best:best=value;stale=0;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:stale+=1
        if epoch>=24 and stale>=15:break
    model.load_state_dict(state);np.savez_compressed(path.with_suffix('.npz'),**{k:v.numpy() for k,v in state.items()})
    save(path.with_suffix('.json'),{'arm':arm,'init':init,'curve':curve,'best_epoch':int(np.argmax(curve))+1,'epochs':len(curve),'seconds':time.time()-started,'checkpoint_sha256':sha(path.with_suffix('.npz'))})
    print('NEURAL',path.name,len(curve),'epochs',round(time.time()-started,1),'sec',flush=True)
    return model

def linear_scores(matrices,q,g):
    scores=np.empty(q.shape,np.float32)
    for j,B in enumerate(matrices):
        mask=g==j
        if mask.any():scores[mask]=(torch.as_tensor(q[mask],device=DEV)@torch.as_tensor(B,device=DEV)).cpu().numpy()
    return scores

def fit_linear(x,g,q,t,vg,G,path):
    tx=torch.as_tensor(x,dtype=torch.float64,device=DEV);vq=torch.as_tensor(q,device=DEV);metric=Metric(q,t,vg,G)
    best=-np.inf;curve={}
    for lam in ps.LAMS:
        B=ps.ease_B(tx,lam);scores=(vq@B.float()).cpu().numpy();v=metric.macro(scores);curve[str(lam)]=v
        if v>best:best=v;pool=B;choice=lam
    matrices=[];sels=[]
    for j in range(G):
        gm=vg==j;em=Metric(q[gm],t[gm],vg[gm]-j,1);query=vq[gm]
        bestB=pool;best=em.macro((query@pool.float()).cpu().numpy());muval=None;cv={'pooled':best}
        xg=tx[torch.from_numpy(g==j).to(DEV)]
        for mu in ps.MUS:
            B=row_space_shrunk(xg,pool,choice,mu) if len(xg)<xg.shape[1] else ps.rc._shrunk_B_dev(xg,pool,choice,mu)
            v=em.macro((query@B.float()).cpu().numpy());cv[str(mu)]=v
            if v>best:best=v;bestB=B;muval=mu
        matrices.append(bestB.float().cpu().numpy());sels.append({'selected_mu':muval,'curve':cv})
    save(path.with_suffix('.json'),{'pooled_lambda':choice,'pooled_curve':curve,'groups':sels})
    # Only final coefficients need persistent full-catalog storage; OOF selections are replayable.
    if path.name.startswith('full'):
        np.save(path.parent/'full_pool.npy',pool.float().cpu().numpy())
        for j,B in enumerate(matrices):np.save(path.parent/f'full_group{j}.npy',B)
    del tx,pool,B;return matrices

def fit_base(x,g,fitids,q,t,vg,G,salt,stem,path):
    matrices=fit_linear(x[fitids],g[fitids],q,t,vg,G,path/f'{stem}_linear')
    trainids=fitids[x[fitids].sum(1)>=2];assert len(trainids)>0
    models={arm:[fit_neural(x[trainids],g[trainids],q,t,vg,G,arm,init,salt,path/f'{stem}_{arm}_{init}') for init in [901,902]] for arm in ['bias','conditioned']}
    return matrices,models

def make_pack(base,x,g,fitids,q,qg,G):
    matrices,models=base;scores=[linear_scores(matrices,q,qg)]
    scores += [np.mean([predict_neural(m,q,qg) for m in models[arm]],axis=0) for arm in ['bias','conditioned']]
    # The inherited function computes 10 indicator columns. Actual labels are <G;
    # remove only the identically-zero trailing indicators to obtain 21+G features.
    pack=inputs(scores,q,qg,x[fitids],g[fitids]);assert G<=10
    assert not np.any(pack['candidate_features'][:,:,21+G:])
    pack['candidate_features']=pack['candidate_features'][:,:,:21+G].copy()
    return pack,scores

def load_data(dataset,seed):
    graphpath=ROOT/('processed_data/benchmark_nnmb_tag_culture.pt' if dataset=='nnmb' else '.local/nhanes-release-repair-20260914/benchmark_macro_release_repaired_v2.pt')
    graph=torch.load(graphpath,weights_only=False);labels,names,_=ps.rc.make_partition(graph,'region' if dataset=='nnmb' else 'ridreth1',graphpath.stem,300)
    edge=graph['user','eats','food'];n=int(graph['food'].num_nodes);ru.SPLIT_UNIT=ps.choose_split_unit(edge.edge_index,n,'auto')
    tr,va,te,*_=ru.split_data_new(edge.edge_index,edge.edge_label_index,seed=seed)
    x=_binary_X(int(graph['user'].num_nodes),n,tr).numpy().astype(np.float32)
    v=_binary_X(len(x),n,va).numpy().astype(np.float32);t=_binary_X(len(x),n,te).numpy().astype(np.float32)
    assert not np.any(x*v) and not np.any(x*t) and not np.any(v*t)
    receipt=ps.split_receipt(tr,va,te,n,ru.SPLIT_UNIT,seed)
    old=json.loads((ROOT/f'logs/survey_missing_controls_20260915/{dataset}_s{seed}.json').read_text());assert receipt==old['split_receipt']
    return x,labels.numpy(),v,t,{'graph':str(graphpath.relative_to(ROOT)),'graph_sha256':sha(graphpath),'groups':names,'split_receipt':receipt}

def run(dataset,seed):
    path=OUT/dataset/f's{seed}';path.mkdir(parents=True,exist_ok=False);started=time.time()
    sources=['setup/survey_gcre.py','docs/SURVEY_GCRE_PROTOCOL_2026-09-15.md','code/survey_gcre_linear.py','code/learned_recipe_fusion.py','code/masked_set_ranker.py','setup/partition_suite.py','setup/run_region_controls.py','code/linear_bases.py','code/RCSYS_utils.py','code/ranking_metrics.py','setup/indic_completion.py']
    receipt={'status':'running','dataset':dataset,'seed':seed,'source_hashes':{p:sha(ROOT/p) for p in sources},'gpu':torch.cuda.get_device_name(0),'phase':'OOF'};save(path/'receipt.json',receipt)
    x,g,val,test,meta=load_data(dataset,seed);G=len(meta['groups']);assert np.all(g>=0);save(path/'data.json',meta)
    eligible=np.flatnonzero(x.sum(1)>=2);fold=np.full(len(x),-1);internal=[]
    rng=np.random.default_rng(2026091500+seed)
    for j in range(G):
        ids=rng.permutation(eligible[g[eligible]==j]);fold[ids]=np.arange(len(ids))%3
    features=[];targets=[];groups=[];oofids=[];candidateids=[];man={'group':g,'fold':fold}
    for k in range(3):
        held=np.flatnonzero(fold==k);other=np.flatnonzero((fold>=0)&(fold!=k));iv=[]
        for j in range(G):
            ids=np.random.default_rng(2026091600+seed*10+k*100+j).permutation(other[g[other]==j]);iv.extend(ids[:max(1,len(ids)//10)])
        iv=np.sort(iv);fit=np.setdiff1d(other,iv);assert not set(held)&(set(fit)|set(iv))
        man.update({f'fold{k}_fit':fit,f'fold{k}_validation':iv,f'fold{k}_held':held})
        q,t=queries(x[iv],20261000+seed*10+k);base=fit_base(x,g,fit,q,t,g[iv],G,20262000+seed*10+k,f'fold{k}',path)
        hq,ht=queries(x[held],20263000+seed*10+k);pack,_=make_pack(base,x,g,fit,hq,g[held],G)
        # Keep only candidate labels/features; no full OOF score cube is needed by classifier.
        features.append(pack['candidate_features']);targets.append(np.take_along_axis(ht,pack['candidate_ids'],axis=1));groups.append(g[held]);oofids.append(held);candidateids.append(pack['candidate_ids'])
        del base,pack;gc.collect();torch.cuda.empty_cache()
        print(dataset,seed,'OOF',k,'complete',flush=True)
    oid=np.concatenate(oofids);assert np.array_equal(np.sort(oid),eligible)
    cf=np.concatenate(features);cy=np.concatenate(targets);og=np.concatenate(groups)
    np.savez_compressed(path/'oof.npz',features=cf,target=cy,oof_group=og,ids=oid,candidate_ids=np.concatenate(candidateids),**man)
    del features,targets,groups
    vid=np.flatnonzero(val.sum(1)>0);tid=np.flatnonzero(test.sum(1)>0);fit=np.arange(len(x))
    receipt['phase']='full base';save(path/'receipt.json',receipt)
    base=fit_base(x,g,fit,x[vid],val[vid],g[vid],G,20264000+seed,'full',path)
    vp,_=make_pack(base,x,g,fit,x[vid],g[vid],G);metric=Metric(x[vid],val[vid],g[vid],G)
    curve=[{'weights':w.tolist(),'score':metric.macro(vp['rr']@w)} for w in WEIGHTS];constant=max(curve,key=lambda c:c['score'])
    # fit_reranker needs candidate-indexed labels; identity candidate IDs give exactly cy.
    training={'candidate_features':cf,'candidate_ids':np.broadcast_to(np.arange(100),cy.shape),'group':og}
    choices=[];best=-np.inf;receipt['phase']='meta selection';save(path/'receipt.json',receipt)
    for leaves in [15,31]:
        for iters in [100,200]:
            model=fit_reranker(training,cy,leaves,iters)
            for eta in [0,.25,.5,.75,1]:
                value=metric.macro(rerank_scores(model,vp,eta));c={'leaves':leaves,'iterations':iters,'eta':eta,'score':value};choices.append(c)
                if value>best:best=value;selected=c;winner=model
            print(dataset,seed,'META',leaves,iters,flush=True)
    selection={'constant':{'selected':constant,'curve':curve},'gcre':{'selected':selected,'curve':choices}}
    save(path/'selection.json',selection);joblib.dump(winner,path/'reranker.joblib')
    receipt.update(phase='selections frozen; test',selection_sha256=sha(path/'selection.json'));save(path/'receipt.json',receipt)
    del vp,cf,cy,training;gc.collect()
    tp,raw=make_pack(base,x,g,fit,x[tid],g[tid],G);em=Metric(x[tid],test[tid],g[tid],G)
    scores={'linear_expert':raw[0],'bias_expert':raw[1],'conditioned_expert':raw[2],'generator':tp['rr']@np.array([.5,.25,.25]),'constant':tp['rr']@np.array(constant['weights']),'gcre':rerank_scores(winner,tp,selected['eta'])}
    arr={'user_id':tid,'group':g[tid],'candidate_ids':tp['candidate_ids']};reports={}
    for name,s in scores.items():
        values=em.values(s);reports[name]=summary(values,g[tid],G)
        for metric,v in values.items():arr[name+'|'+metric]=v
    # Full pooled replay anchors the new scoring path to existing table values.
    pool=np.load(path/'full_pool.npy');pv=em.values((torch.as_tensor(x[tid],device=DEV)@torch.as_tensor(pool,device=DEV)).cpu().numpy())
    oldrec=json.loads((ROOT/f'logs/survey_missing_controls_20260915/{dataset}_s{seed}.json').read_text())
    with np.load(ROOT/oldrec['reference_array'],allow_pickle=False) as old:
        prefix=f's{seed}|' if dataset=='nnmb' else '';order=np.argsort(old[prefix+'_user_id']);assert np.array_equal(tid,old[prefix+'_user_id'][order])
        dev=max(float(np.max(np.abs(v-old[prefix+'global_tuned|'+k][order]))) for k,v in pv.items());assert dev<=2e-5,dev
        arr['pooled|ndcg@20']=old[prefix+'global_tuned|ndcg@20'][order]
    recall=np.take_along_axis(test[tid],tp['candidate_ids'],axis=1).sum(1)/test[tid].sum(1);arr['candidate_recall100']=recall
    assert np.all(np.take_along_axis(x[tid],tp['candidate_ids'],axis=1)==0)
    np.savez_compressed(path/'test_arrays.npz',**arr)
    result={'status':'complete','dataset':dataset,'seed':seed,'models':reports,'candidate_recall100':float(np.mean([recall[g[tid]==j].mean() for j in range(G)])),'pooled_replay_max_abs':dev,'seconds':time.time()-started}
    save(path/'results.json',result)
    for p,h in receipt['source_hashes'].items():assert sha(ROOT/p)==h
    receipt.update(status='complete',phase='complete',seconds=time.time()-started,checkpoint_hashes={p.name:sha(p) for p in path.iterdir() if p.suffix in ['.npz','.npy','.joblib']},results_sha256=sha(path/'results.json'));save(path/'receipt.json',receipt)
    print('COMPLETE',dataset,seed,{n:round(v['ndcg@20']['macro'],6) for n,v in reports.items()},round(result['seconds'],1),'sec',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['nnmb','nhanes'],required=True);ap.add_argument('--seeds',type=int,nargs='+',default=list(range(42,52)));a=ap.parse_args()
    OUT.mkdir(exist_ok=True);(OUT/'.gitignore').write_text('*.npz\n*.npy\n*.joblib\n')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);ps.DEVICE=DEV;ps.device_gate()
    for seed in a.seeds:
        path=OUT/a.dataset/f's{seed}'
        if path.exists():
            rec=json.loads((path/'receipt.json').read_text());assert rec['status']=='complete','Incomplete run requires inspection'
            assert all(sha(ROOT/p)==h for p,h in rec['source_hashes'].items());continue
        run(a.dataset,seed)
    print('DATASET COMPLETE',a.dataset,flush=True)
if __name__=='__main__':main()
