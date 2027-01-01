from pathlib import Path
import numpy as np
import pandas as pd
from protocol import SITES,years
from professional import events
from glob import glob
def files(pattern):
    return pd.concat([pd.read_csv(x) for x in sorted(glob('cache/'+pattern+'.csv'))])
def export(a,name):
    a.to_csv('tables/'+name+'.csv')
def groups(d,a):
    links={u:u for u in a.u.unique()}
    def root(v):
        while links[v]!=v:v=links[v]
        return v
    keys=set(zip(a.t,a.u))
    for t,b,_ in events(d):
        g=[u for u in b if (t,u) in keys]
        for u in g[1:]:links[root(u)]=root(g[0])
    return {u:root(u) for u in links}
def mean(a):
    return a.groupby(['m','d','u']).N.mean().groupby(['m','d']).mean().unstack()[SITES]
a=files('*tree')
b=files('*uniform')
assert len(a[a.m=='Route'])==len(b[b.m=='UFull'])
z=a[a.m=='UniformFit'].merge(b[b.m=='UFull'],on=['d','t','u','f'])
assert len(z)==len(a[a.m=="UniformFit"]) and np.allclose(z.N_x,z.N_y)
n=files('*net')
n.m=n.m.str[:-1]
export(n[n.d=='RFC'].groupby(['m','u']).N.mean().groupby('m').mean(),'refit')
s=files('*sch')
s.m='SCH'
a=pd.concat([a,b,s,n[n.d!='RFC']])
val=pd.concat([files('*choice'),files('*tune')],ignore_index=True)
export(val.set_index(['d','method','steps']),'tuning')
choice=[]
for name,one,two in [('Select','UFull','Route'),('Base','UBase','Raw'),('Pair','UPair','NoGroup'),('Abs','UAbs','NoRank')]:
    for d in SITES:
        v=val[(val.d==d)&val.method.isin([one,two])]
        w=v.loc[v.N.idxmax()]
        choice.append([d,name,w.method,w.steps,w.N])
        a=pd.concat([a,a[(a.d==d)&(a.m==w.method)].assign(m=name)])
export(pd.DataFrame(choice,columns=['d','m','source','steps','dev']).set_index(['d','m']),'choice')
a=a.groupby(['d','t','u','f','m'],as_index=False)[['docs','degree','n','N','R','RR']].mean()
a.to_csv('cache/paired.csv',index=False)
for f in [25,50,100]:
    x=a[a.f==f]
    export(mean(x),'gain'+str(f))
    if f!=100:continue
    for m in ['R','RR']:export(mean(x.assign(N=x[m])),'full'+m)
    export(mean(x[x.docs==1]),'short')
    export(mean(x[(x.degree>0)&(x.degree<=2)]),'sparse')
    export(x.groupby(['d','t','m']).N.mean(),'annual')
rows=[]
for d in SITES:
    x=a[(a.d==d)&(a.f==100)]
    p=x.pivot(index=['u','t'],columns='m',values='N')
    assert not p.isna().any().any() and set(p.index.get_level_values('t'))==set(years(d)[2])
    ids=groups(d,x)
    for m in ['Walk3','Base','Pair','Abs','SCH','UFull','Route','RA']:
        delta=p.Select-p[m]
        z=delta.groupby(level='u').mean()
        h=z.groupby(ids).agg(['sum','size'])
        idx=np.random.default_rng(744).integers(len(h),size=(5000,len(h)))
        q=h['sum'].values[idx].sum(1)/h['size'].values[idx].sum(1)
        leave=[delta[delta.index.get_level_values('t')!=t].groupby(level='u').mean().mean() for t in years(d)[2]]
        rows.append([d,m,len(p),len(z),len(h),h['size'].max(),z.mean(),*np.quantile(q,[.025,.975]),min(leave),max(leave),(z>0).sum(),(z<0).sum()])
export(pd.DataFrame(rows,columns='d ref queries people clusters largest delta lo hi minyear maxyear wins losses'.split()).set_index(['d','ref']),'contrasts')
export(files('isolated').groupby('d').agg(count=('u','size'),Title=('Title','mean'),Recent=('Recent','mean')),'isolated')
print(mean(a[a.f==100]).round(4))
q=a[(a.f==100)&(a.m=='Select')]
assert len(q)==3364
assert not q.duplicated(['d','t','u']).any()
counts=q.assign(one=q.docs==1,low=q.degree.between(1,2),zero=q.degree==0)
export(counts.groupby('d').agg(requests=('u','size'),candidates=('n','sum'),one=('one','sum'),low=('low','sum'),zero=('zero','sum')),'coverage')
for d in SITES:
    for t in years(d)[2]:
        A=a[(a.d==d)&(a.t==t)]
        for f in [25,50,100]:
            z=A[A.f==f]
            assert z.groupby('m').u.nunique().eq(z.u.nunique()).all()
            assert z.groupby('u').n.nunique().eq(1).all()
