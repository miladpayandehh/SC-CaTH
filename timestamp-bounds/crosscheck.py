"""Reconcile query strata for all models and compare Gate with the best observed reference."""
from summarize import *
rows=[];out=[];summary=[];bygroup=[]
for d in DATA:
    for mode in ['All','Active','Hard','Matched']:
        for k in (7,8,9):
            q=np.load(P/f'{d}-{k}-{mode}-queries.npz')
            for s in range(10):
                f=np.load(P/f'{d}-{k}-{mode}-dual-{s}.npz')
                r=f['ranks'];m=q['positives'];n=np.repeat(np.arange(len(m)),m);l=np.cumsum(m)-m
                assert np.array_equal(f['top'][n[r<=10],r[r<=10]-1],q['targets'][r<=10])
                first=np.minimum.reduceat(r,l)
                dcg=np.add.reduceat(np.where(r<=10,1/np.log2(1.+r),0),l)
                expected=np.stack([dcg/np.cumsum(1/np.log2(2+np.arange(10)))[np.minimum(m,10)-1],1/first]+[np.add.reduceat((r<=v).astype(float),l)/m for v in [5,10,20]],1)
                assert np.allclose(expected,f['stats'],rtol=0,atol=2e-12)
                frame=pd.DataFrame(expected,columns='N rr r5 r10 r20'.split())
                frame=frame.assign(seed=s,u=q['anchor'],k=k,method='Dual',positives=m)
                rows.append(frame)
            rows.append(load(d,k,mode))
        data=pd.concat(rows,ignore_index=True);rows=[]
        b=data.groupby(['method','u','k','positives'])['N rr r5 r10 r20'.split()].mean().reset_index()
        a=b.groupby(['method','u'])['N rr r5 r10 r20'.split()].mean().groupby(level=0).mean()
        for label,groups in [('targets',pd.cut(b.positives,[0,10,50,100,np.inf],labels=['1-10','11-50','51-100','101+'])),('fold',b.k)]:
            z=b.assign(group=groups).groupby(['method','group'],observed=True).N.agg(['size','mean']).reset_index()
            assert np.allclose((z['size']*z['mean']).groupby(z.method).sum()/z.groupby('method')['size'].sum(),b.groupby('method').N.mean(),rtol=0,atol=1e-12)
            bygroup.append(z.assign(dataset=d,pool=mode,stratum=label))
        a['queryN']=b.groupby('method').N.mean()
        summary.append(a.reset_index().assign(dataset=d,pool=mode))
        ref=a.drop(['Event','Mid','Global','Gate']).N.idxmax()
        mat=data.groupby(['method','u','seed']).N.mean().unstack()
        x=mat.loc[ref].dropna(axis=1).to_numpy()
        out.append([d,mode,ref,*resample(mat.loc['Gate'].to_numpy()-x)[:3]])
        print(d,mode,len(data),flush=True)
pd.concat(summary).to_csv(R/'allmetrics.csv',index=False)
pd.concat(bygroup).to_csv(R/'allgroups.csv',index=False)
df=pd.DataFrame(out,columns='dataset pool reference delta lower upper'.split())
df.to_csv(R/'reference.csv',index=False)
with open(R/'reference.tex','w') as f:
    for name,item in zip(['Enron','High','Primary','EU','Bills','NDC'],df.query("pool=='All'").itertuples()):
        print(' & '.join([name,item.reference]+[f'{x:.5f}' for x in (item.delta,item.lower,item.upper)])+r' \\',file=f)
