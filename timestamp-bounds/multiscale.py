"""Additional supervised hypergraph comparator, independently trained and scored."""
from learn import *
from evaluate import layout,design
import pandas as pd
def smooth(e,feat):
    n=len(feat);h=H(e,n)
    a=1/np.sqrt(np.maximum(1,h.sum(0).A1))
    return a[:,None]*(h.T@((h@(feat*a[:,None]))/h.sum(1).A))
def features(d):
    t,e,n=source(d);out={}
    for k in [3,4,5,7,8,9]:
        b=lambda r:t.searchsorted(t[len(e)*r//10-1],side='right')
        node=load(d,k)[-1][1:].numpy()
        out[k]=torch.tensor(np.column_stack([smooth(e[l:b(k)],node) for l in (0,b(k-1))]),dtype=torch.float32)
    return out
class Dual(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Sequential(nn.Linear(16,8),nn.ReLU())
        self.dec=nn.Sequential(nn.Linear(24,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,X,i,j):
        z=self.emb(X);return self.dec(torch.cat([z[i],z[j],z[i]*z[j]],1)).flatten()
def run2(d):
    ts=time.perf_counter();z=features(d)
    tr=[load(d,k) for k in [3,4,5]];models=[]
    for s in range(10):
        torch.manual_seed(1024+s);sub=sample(tr,s);model=Dual()
        opt=torch.optim.AdamW(model.parameters(),lr=.009,weight_decay=.001)
        y=torch.cat([row[2] for row in sub])
        for _ in range(32):
            pred=torch.cat([model(z[3+t],f[0],f[1]) for t,f in enumerate(sub)])
            loss=nn.functional.binary_cross_entropy_with_logits(pred,y);opt.zero_grad();loss.backward();opt.step()
        models.append(model.eval())
    del tr
    torch.save([m.state_dict() for m in models],'weights/'+d+'-dual.pt')
    rows=[]
    for k in [7,8,9]:
        i,j,y,x,tie,modes=design(d,k)
        cases={name:layout(i,j,y,x,tie,mask) for name,mask in modes.items()}
        ids=np.flatnonzero(np.isin(i,i[y]));scores=np.zeros(len(i),'f')
        for s,model in enumerate(models):
            with torch.no_grad():
                for sl in np.array_split(ids,1+len(ids)//65536):
                    scores[sl]=model(z[k],i[sl],j[sl]).numpy()
            for name,(u,num,den,pos,rec,rank) in cases.items():
                stat,r,top=rank(scores);m=np.repeat(np.arange(len(u)),den)
                assert (r>0).all() and (r<=num[m]).all()
                dcg=np.add.reduceat(np.where(r<=10,1/np.log2(r.astype(float)+1),0),np.cumsum(den)-den)
                ideal=np.cumsum(1/np.log2(np.arange(2,12)))[np.minimum(den,10)-1]
                assert np.allclose(dcg/ideal,stat[:,0],atol=1.e-12,rtol=0)
                np.savez_compressed(f'records/{d}-{k}-{name}-dual-{s}',ranks=r,top=top.astype('int16'),stats=stat)
                rows.append(pd.DataFrame(dict(pool=name,seed=s,k=k,u=u,N=stat[:,0])))
    df=pd.concat(rows);a=df.groupby(['pool','u']).N.mean().groupby(level=0).mean()
    a.to_csv(f'results/{d}-dual.csv');print(d,len(df),time.perf_counter()-ts,flush=True)
if __name__=='__main__':
    for name in DATA:run2(name)
