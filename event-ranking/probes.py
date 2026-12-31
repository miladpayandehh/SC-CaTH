"""Diffusion, decayed common neighbors and grouped exposure diagnostics."""
from run import *
from build import read,incidence,div
from scipy.linalg import solve
def probe(d):
    t,e,n=read(d); rows=[]; details=[]
    for k in (7,8,9):
        q=get(d,k); i,j,y,x,meta=q
        a=meta[0]
        h=incidence(e[:a],n)
        s=h.sum(1).A1
        for half in [np.inf,.1]:
            w=np.exp2(-np.arange(a-1,-1,-1)/(half*len(t)))/(s-1)
            P=(h.T@h.multiply(w[:,None])).toarray()
            np.fill_diagonal(P,0)
            norm=P.sum(1)
            name='Walk' if np.isinf(half) else 'Decay'
            rows.append(metrics(d,k,name+'RA',-1,(div(P,norm)@P)[i,j],q))
            T=div(P,norm[:,None])
            Z=solve(np.eye(n)-.85*T,.15*np.eye(n))
            rows.append(metrics(d,k,name+'PPR',-1,Z[i,j],q))
        for a1 in [np.ones(len(y),bool),y]:
            b=x[a1]; details.append([d,k,*meta,int(a1.sum()),int(sum(b[:,8]==0)),int(sum(b[:,8]==1)),int(sum(b[:,22]>0)),int(sum(b[:,20]==0))])
    pd.concat(rows).to_csv('results/'+d+'_walk.csv.gz',index=False)
    return details
if __name__=='__main__':
    stats=[]
    for d in real:
        stats.extend(probe(d));print(d,flush=True)
    pd.DataFrame(stats,columns='dataset fold trainend testend t0 t1 active risk pos queries events nodes subset zero_cn one_cn joint no_slots'.split()).to_csv('results/design.csv',index=False)
