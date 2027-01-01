from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from professional import events,risk
from features import csr
from protocol import SITES,years
def audit(d):
    E=events(d)
    rows=[]
    for y in sorted({t for t,_,_ in E if t>=min(z[0] for z in E)+4}):
        h,c,p,V,q=risk(E,y)
        u=sorted(v for v in q if len(p[v])==1)
        if not u:continue
        H=csr([b for _,b,_ in h],max(c)+1)
        T=TfidfVectorizer(stop_words='english',dtype=np.float32).fit_transform([s for _,_,s in h])
        X=normalize(H.T@T)
        sim=(X[u]@X[V].T).toarray()
        act=np.array([sum(k>=y-2 for k in c[v]) for v in V])
        for z,a in enumerate(u):
            pool=np.array(V)!=a
            tie=np.random.default_rng(y*100000+a).random(pool.sum())
            truth=np.isin(np.array(V)[pool],q[a])
            top=[]
            for values in [sim[z],act]:
                order=np.lexsort((tie,-values[pool]))[:10]
                disc=1/np.log2(np.arange(len(order))+2)
                top.append(disc@truth[order]/disc[:truth.sum()].sum())
            rows.append([d,y,a,len(c[a]),*top])
    return rows
if __name__=='__main__':
    a=pd.DataFrame([z for d in SITES for z in audit(d)],columns=['d','t','u','docs','Title','Recent'])
    a.to_csv('cache/isolated.csv',index=False)
    print(a.groupby('d').agg(queries=('u','size'),people=('u','nunique'),Title=('Title','mean'),Recent=('Recent','mean')))
