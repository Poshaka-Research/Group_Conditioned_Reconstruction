"""Out-of-fold utility gates and candidate-level recipe ranking features."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

WEIGHTS = np.array([[i/4,j/4,(4-i-j)/4] for i in range(5) for j in range(5-i)])


def macro_weights(group: np.ndarray) -> np.ndarray:
    _, inverse, counts = np.unique(group, return_inverse=True, return_counts=True)
    return len(group)/(len(counts)*counts[inverse])


def inputs(scores: list, query: np.ndarray, group: np.ndarray, train: np.ndarray, train_group: np.ndarray) -> dict:
    if query.ndim != 2 or train.ndim != 2 or train.shape[1] != query.shape[1]:
        raise ValueError('Query and training matrices must have aligned item dimensions')
    for name, ids, rows in (('group', group, len(query)), ('train_group', train_group, len(train))):
        if (not isinstance(ids, np.ndarray) or ids.shape != (rows,)
                or not np.issubdtype(ids.dtype, np.integer)
                or np.any((ids < 0) | (ids >= 10))):
            raise ValueError(f'{name} must contain one integer cuisine ID in [0, 9] per row')
    eligible = query == 0
    if not (eligible.sum(1)>=100).all(): raise ValueError('Need 100 eligible candidates')
    rr=[]; zs=[]; tops=[]; features=[np.log1p(query.sum(1))]
    for score in scores:
        if score.shape!=query.shape or not np.isfinite(score).all(): raise ValueError('Invalid scores')
        order=np.argsort(-np.where(eligible,score,-np.inf),axis=1,kind='stable')
        rank=np.empty_like(order)
        np.put_along_axis(rank,order,np.broadcast_to(np.arange(1,query.shape[1]+1),query.shape),axis=1)
        rr.append(np.where(eligible,1/(60+rank),0))
        count=eligible.sum(1,keepdims=True)
        mean=np.where(eligible,score,0).sum(1,keepdims=True)/count
        std=np.sqrt(np.where(eligible,(score-mean)**2,0).sum(1,keepdims=True)/count)
        z=np.where(eligible,(score-mean)/np.maximum(std,1e-8),0)
        zs.append(z); top=order[:,:20]; tops.append(top)
        topz=np.take_along_axis(z,top,axis=1)
        p=np.exp(topz-topz.max(1,keepdims=True)); p/=p.sum(1,keepdims=True)
        features += [topz[:,0]-topz[:,1],topz[:,0]-topz[:,-1],-(p*np.log(np.maximum(p,1e-30))).sum(1)]
    for i,j in ((0,1),(0,2),(1,2)):
        features.append((tops[i][:,:,None]==tops[j][:,None,:]).any(2).mean(1))
    # All frequency features originate in this predicting model's training subset.
    pop=np.log1p(train.sum(0))/np.log1p(len(train))
    gp=np.stack([np.log1p(train[train_group==g].sum(0))/np.log1p(max(1,(train_group==g).sum())) for g in range(10)])
    rr=np.stack(rr,axis=2).astype(np.float32); zs=np.stack(zs,axis=2).astype(np.float32)
    qf=np.stack(features,axis=1).astype(np.float32)
    generator=rr@np.array([.5,.25,.25],dtype=np.float32)
    ids=np.argsort(-np.where(eligible,generator,-np.inf),axis=1,kind='stable')[:,:100]
    r=np.arange(len(query))[:,None]
    cf=np.concatenate([rr[r,ids,:]*60,zs[r,ids,:],np.broadcast_to(qf[:,None,:],(len(query),100,qf.shape[1])),np.broadcast_to(pop,(len(query),len(pop)))[r,ids,None],gp[group[:,None],ids,None],np.broadcast_to(np.eye(10)[group,None,:],(len(query),100,10))],axis=2).astype(np.float32)
    return dict(rr=rr, qf=qf, candidate_features=cf, candidate_ids=ids, group=group, query=query)


def gate_features(pack: dict, cuisine: bool) -> np.ndarray:
    return np.column_stack([pack['qf'],np.eye(10)[pack['group']]]) if cuisine else pack['qf']


def fit_gate(pack: dict, utilities: np.ndarray, kind: str, cuisine: bool, strength: int) -> dict:
    x=gate_features(pack,cuisine); scaler=StandardScaler().fit(x); x=scaler.transform(x)
    weight=macro_weights(pack['group'])
    if kind=='ridge':
        models=[Ridge(alpha=strength).fit(x,utilities,sample_weight=weight)]
    elif kind=='tree':
        models=[HistGradientBoostingRegressor(max_leaf_nodes=strength,max_iter=100,learning_rate=.05,l2_regularization=10,early_stopping=False,random_state=12093001).fit(x,utilities[:,j],sample_weight=weight) for j in range(len(WEIGHTS))]
    else: raise ValueError(kind)
    return dict(models=models,scaler=scaler,kind=kind,cuisine=cuisine)


def gate_scores(model: dict, pack: dict) -> tuple:
    x=model['scaler'].transform(gate_features(pack,model['cuisine']))
    pred=model['models'][0].predict(x) if model['kind']=='ridge' else np.column_stack([m.predict(x) for m in model['models']])
    choice=pred.argmax(1)
    return np.einsum('nmc,nc->nm',pack['rr'],WEIGHTS[choice]),choice


def fit_reranker(pack: dict, target: np.ndarray, leaves: int, iterations: int):
    ids=pack['candidate_ids']; y=np.take_along_axis(target,ids,axis=1).reshape(-1)
    weight=np.repeat(macro_weights(pack['group']),100)
    return HistGradientBoostingClassifier(max_leaf_nodes=leaves,max_iter=iterations,learning_rate=.05,l2_regularization=10,early_stopping=False,random_state=12093002).fit(pack['candidate_features'].reshape(len(y),-1),y,sample_weight=weight)


def rerank_scores(model, pack: dict, eta: float) -> np.ndarray:
    if not 0<=eta<=1: raise ValueError('Invalid blend')
    ids=pack['candidate_ids']; n=len(ids)
    prob=model.predict_proba(pack['candidate_features'].reshape(n*100,-1))[:,1].reshape(n,100)
    order=np.argsort(-prob,axis=1,kind='stable'); rank=np.empty_like(order)
    np.put_along_axis(rank,order,np.broadcast_to(np.arange(1,101),rank.shape),axis=1)
    inside=(1-eta)/(60+np.arange(1,101)[None,:])+eta/(60+rank)
    generator=pack['rr']@np.array([.5,.25,.25])
    # Positive candidate scores, negative background preserves generator order.
    out=generator-1
    np.put_along_axis(out,ids,inside,axis=1)
    return out
