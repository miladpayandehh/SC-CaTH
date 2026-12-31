"""Paired estimates. All intervals conditional on fixed networks and event windows."""
from audit import audit,trades
from build import real,Path
import pandas as pd,numpy as np
out=Path('results')
def load(d,diagnostics=True):
    r=pd.concat([pd.read_csv(out/(d+s+'.csv.gz'),dtype={'ranks':str,'target_ids':str}) for s in (['','_neural','_walk'] if d in real else [''])],ignore_index=True)
    assert set(r.fold)=={7,8,9}
    for (m,k),g in r.groupby(['model','fold']):
        if g.seed.max()>=0: assert set(g.seed)==(set(range(5)) if d in real else {0})
    if diagnostics:audit(d,r)
    return r
def ci(delta):
    rng=np.random.default_rng(10001)
    g=delta.groupby(level='anchor').agg(['sum','size']).to_numpy()
    samples=[];null=[]
    for _ in range(50):
        ix=rng.integers(0,len(g),(200,len(g)))
        samples.extend(g[ix,0].sum(1)/g[ix,1].sum(1))
        null.extend((rng.choice([-1,1],size=ix.shape)@g[:,0])/len(delta))
    p=(1+sum(np.abs(null)>=abs(delta.mean())-1e-14))/10001
    return [len(delta),len(g),delta.mean(),*np.quantile(samples,[.025,.975]),p]
def summarize(check=True):
    trades()
    metrics=['ndcg','recall','rr','recall5','recall20']
    summaries=[]; strat=[]; comp=[]; seed=[]; fold=[]
    for d in real:
        r=load(d,check)
        z=r.groupby(['model','anchor','fold','degree','positives','candidates'])[metrics].mean().reset_index()
        tab=z.groupby('model')[metrics].mean().reset_index()
        seed.append(r.groupby(['dataset','model','seed'])[metrics].mean().reset_index())
        summaries.append(tab.assign(dataset=d))
        fold.append(z.groupby(['model','fold'])[metrics].mean().reset_index().assign(dataset=d))
        z['stratum']=np.where(z.degree<=10,'1-10','11+')
        strat.append(z.groupby(['model','stratum']).agg(n=('ndcg','size'),ndcg=('ndcg','mean'),recall=('recall','mean')).reset_index().assign(dataset=d))
        b=z.pivot(index=['anchor','fold'],columns='model',values='ndcg')
        assert b.notna().all().all()
        for a,c in [('Full','Control'),('Full','Pair'),('Full','Joint'),('Joint','Control'),('MLP','MLPpair')]:
            comp.append([d,a,c,*ci(b[a]-b[c])])
    for nm,items in [('summary',summaries),('degree',strat),('seeds',seed),('folds',fold)]:
        pd.concat(items).to_csv(out/(nm+'.csv'),index=False)
    t=pd.DataFrame(comp,columns='dataset model reference n anchors diff low high p'.split())
    idx=t.index[(t.model=='Full')&(t.reference=='Control')]
    ps=t.loc[idx].sort_values('p').p
    t.loc[ps.index,'holm']=np.minimum(1,np.maximum.accumulate(ps.to_numpy()*np.arange(len(ps),0,-1)))
    t.to_csv(out/'contrasts.csv',index=False)
    sim=[]
    for m in ['block','closure','uniform']:
        for seed_id in range(5):
            d=m+str(seed_id)
            r=load(d,check); row=r.groupby('model').ndcg.mean().to_dict()
            sim.append(dict(regime=m,graph=100+seed_id,**row))
    pd.DataFrame(sim).to_csv(out/'simulation.csv',index=False)
if __name__=='__main__':summarize()
