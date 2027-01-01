import sys
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from neural import Career,transform
from rank7 import train_rows,metrics,load,groups
from protocol import years

MODES=['CaTH','Equal','Flat','Static','Degree','Age','Linear','NoAux','NoGroup','NoTransfer','NoWalk','NoCareer','NoDecay','NoGate','Small','Slow','NoScale','Floor','Clip']
def inputs(x,mode):
    a=x[:,:24].copy()
    for name,ids in [('NoGroup',[20,21]),('NoTransfer',[22,23]),('NoWalk',[19]),('NoCareer',list(range(8))),('NoDecay',[9,13,14,17,18,19,22,23])]:
        if mode==name:a[:,ids]=0
    return torch.log1p(torch.from_numpy(a)) if mode=='NoScale' else transform(a)

def setup(mode):
    net=Career()
    if mode=='Small':
        for k,n in [('base',11),('rel',19),('bridge',24)]:
            setattr(net,k,torch.nn.Sequential(torch.nn.Linear(n,16),torch.nn.SiLU(),torch.nn.Linear(16,8),torch.nn.SiLU(),torch.nn.Linear(8,1)))
    if mode in ('Degree','Age','Static','Linear'):
        net.route=torch.nn.Linear(6 if mode=='Linear' else 1,3)
    return net
def forward(net,z,mode):
    if mode=='Flat':return net.flat(z).ravel(),None
    p=net.base(z[:,:11])
    r=net.rel(torch.cat((z[:,:8],z[:,11:22]),1))
    b=net.bridge(z)
    e=torch.cat((p,r,b),1)
    a=z[:,[0,1,2,3,11,13]]
    if mode in ('Equal','NoGate'):return e.mean(1),e
    if mode=='Static':a=a[:,:1]*0
    if mode=='Age':a=a[:,2:3]
    if mode=='Degree':a=a[:,4:5]
    return (net.route(a).softmax(1)*e).sum(1),e

def run(d):
    tr,val,test=years(d)
    a=train_rows(d,False)
    a=a[a[:,-1]==1]
    y=torch.from_numpy(a[:,-2].copy())
    rows=load(d,val,100)
    rng=np.random.default_rng(43)
    ix=np.concatenate([np.r_[np.where(rows[3][l:h])[0],rng.permutation(np.where(~rows[3][l:h])[0])[:128]]+l for l,h in groups(rows[1])])
    dev=tuple(x[ix] for x in rows)
    del rows
    modes=MODES if d=='RFC' else MODES[:3]
    models={};traces=[]
    for seed in range(3):
        for mode in modes:
            torch.manual_seed(710+seed)
            net=setup(mode)
            raw=inputs(a,mode)
            mu=raw.mean(0)
            sd=raw.std(0).clamp(min=.3 if mode=='Floor' else .15)
            cap=3 if mode=='Clip' else 6
            x=((raw-mu)/sd).clamp(-cap,cap)
            v=((inputs(dev[0],mode)-mu)/sd).clamp(-cap,cap)
            opt=torch.optim.AdamW(net.parameters(),lr=.003 if mode=='Slow' else .006,weight_decay=.001)
            rng=torch.Generator().manual_seed(1100+seed)
            best=-1
            for step in range(1,201):
                ids=torch.randint(len(y),(1024,),generator=rng)
                s,e=forward(net,x[ids],mode)
                loss=F.binary_cross_entropy_with_logits(s,y[ids])
                if mode!='NoAux' and e is not None:loss=loss+F.binary_cross_entropy_with_logits(e,y[ids,None].expand_as(e))
                opt.zero_grad();loss.backward();opt.step()
                if step in [50,100,200]:
                    with torch.no_grad():
                        valpred=forward(net,v,mode)[0].numpy()
                        score=metrics(d,val,100,dev,{mode:valpred}).N.mean()
                        traces.append([d,mode,seed,step,loss.item(),score])
                        if score>best:
                            best=score
                            import copy
                            models[mode+str(seed)]=(copy.deepcopy(net),mode,mu,sd,cap)
            print(d,mode,seed,best,flush=True)
    pd.DataFrame(traces,columns=['d','m','s','step','batchloss','validation']).to_csv(f'cache/{d}trace.csv',index=False)
    with torch.no_grad():
        for t in test:
            rows=load(d,t,100)
            result={}
            for key,(net,mode,mu,sd,cap) in models.items():
                scores=[]
                for part in np.array_split(rows[0],1+len(rows[0])//32768):
                    z=((inputs(part,mode)-mu)/sd).clamp(-cap,cap)
                    scores.append(forward(net,z,mode)[0].numpy())
                result[key]=np.concatenate(scores)
            metrics(d,t,100,rows,result).to_csv(f'cache/{d}{t}net.csv',index=False)
if __name__=='__main__':
    for d in sys.argv[1:]:run(d)
