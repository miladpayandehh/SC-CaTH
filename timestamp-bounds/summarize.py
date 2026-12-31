"""Independently reconstruct each metric and estimate paired, user-weighted effects."""
from prepare import *
import pandas as pd
P=Path('records');R=Path('results')
def load(d,k,pool):
    q=np.load(P/f'{d}-{k}-{pool}-queries.npz')
    u=q['anchor'];m=q['positives'];length=q['size'];pos=q['targets']
    assert np.all((m<=length)&(m>0))
    n=np.repeat(np.arange(len(u)),m);offset=np.cumsum(m)-m
    frames=[]
    for seed in range(10):
        z=np.load(P/f'{d}-{k}-{pool}-{seed}.npz')
        for name,stat,r,top in zip(z['models'],z['stats'],z['ranks'],z['top']):
            assert (r>0).all() and (r<=length[n]).all()
            assert len(set((n.astype('int64')*10000+r).tolist()))==len(n)
            first=np.minimum.reduceat(r,offset)
            good=r<=10
            assert np.array_equal(top[n[good],r[good]-1],pos[good])
            weights=1/np.log2(2+np.arange(10))
            dcg=np.add.reduceat(np.where(good,1/np.log2(r.astype(float)+1),0),offset)
            expected=np.stack([dcg/np.cumsum(weights)[np.minimum(m,10)-1],1/first]+[np.add.reduceat((r<=v).astype(float),offset)/m for v in [5,10,20]],1)
            assert np.allclose(expected,stat,rtol=0,atol=2e-12)
            f=pd.DataFrame(stat,columns=['N','rr','r5','r10','r20'])
            f['u']=u;f['positives']=m;f['size']=length;f['seed']=seed;f['method']=str(name)
            if name in ('Event','Gate','Global'):
                f['bound']=z[name].max(1);f['change']=(z[name].max(1)>1e-12).astype(float)
            frames.append(f)
    return pd.concat(frames,ignore_index=True).assign(k=k)
def resample(matrix):
    rng=np.random.default_rng(3719);n,s=matrix.shape
    scores=matrix.mean(1);draw=[];null=[]
    for _ in range(50):
        counts=rng.multinomial(n,np.full(n,1/n),size=100)
        ids=rng.integers(0,s,size=(100,s))
        draw.extend(np.take_along_axis(counts@matrix/n,ids,axis=1).mean(1))
        null.extend((rng.choice([-1,1],size=counts.shape)@scores)/n)
    return [scores.mean(),*np.quantile(draw,[.025,.975]),(1+np.sum(abs(np.asarray(null))>=abs(scores.mean())-1e-14))/5001]
def summarize(d):
    tables=[];comparisons=[];breakouts=[];counts=[];seedtable=[]
    for mode in ['All','Active','Hard','Matched']:
        frame=pd.concat([load(d,k,mode) for k in (7,8,9)],ignore_index=True)
        counts.append([d,mode,len(frame)])
        cols=['N','rr','r5','r10','r20','bound','change']
        a=frame.groupby(['method','u','k','positives'])[cols].mean().reset_index()
        b=a.groupby(['method','u'])[cols].mean().reset_index()
        summary=b.groupby('method')[cols].mean()
        summary['queryN']=a.groupby('method').N.mean()
        summary['users']=b.groupby('method').u.size()
        summary['queries']=a.groupby('method').u.size()
        tables.append(summary.reset_index().assign(dataset=d,pool=mode))
        ss=frame.groupby(['method','seed','u']).N.mean().groupby(level=[0,1]).mean().reset_index()
        seedtable.append(ss.assign(dataset=d,pool=mode))
        for label,group in [('fold',a.k),('targets',pd.cut(a.positives,[0,10,50,100,9999],labels=['1-10','11-50','51-100','101+']))]:
            detail=a.assign(group=group).groupby(['method','group'],observed=True).N.agg(['size','mean']).reset_index()
            breakouts.append(detail.assign(dataset=d,pool=mode,stratum=label))
        data=frame[frame.method.isin(['Base','Control','Event','Mid','Gate','Global'])]
        pivot=data.groupby(['method','u','seed']).N.mean().unstack()
        for m,c in [('Gate','Mid'),('Event','Mid'),('Gate','Base'),('Gate','Global'),('Event','Control')]:
            arr=(pivot.loc[m]-pivot.loc[c]).to_numpy()
            assert arr.shape[1]==10 and np.isfinite(arr).all()
            comparisons.append([d,mode,m,c,*resample(arr)])
    for typ,f in [('means',pd.concat(tables)),('strata',pd.concat(breakouts)),('seeds',pd.concat(seedtable)),('diff',pd.DataFrame(comparisons,columns='dataset pool method against delta low high p'.split())),('checked',pd.DataFrame(counts,columns='dataset pool rows'.split()))]:
        f.to_csv(R/f'{d}-{typ}.csv',index=False)
    print(d,sum(x[2] for x in counts),flush=True)
def combine():
    for suf in 'means diff strata seeds checked pools timing selection'.split():
        a=pd.concat([pd.read_csv(R/f'{d}-{suf}.csv').assign(dataset=d) for d in DATA],ignore_index=True)
        if suf=='diff':
            ii=a.dataset.str.startswith('contact')&(a.method=='Gate')&(a.against=='Mid')&(a.pool=='All')
            z=a[ii].sort_values('p')
            a.loc[z.index,'holm']=np.minimum(1,np.maximum.accumulate(z.p.to_numpy()*[2,1]))
        a.to_csv(R/(suf+'.csv'),index=False)
if __name__=='__main__':
    for d in sys.argv[1:] or DATA:
        while not (R/f'{d}-timing.csv').exists():time.sleep(3)
        summarize(d)
    if not sys.argv[1:]:combine()
