"""Fit all scorers using the same historical rows. Vendor encoders are external."""
from prepare import *
import torch,torch.nn as nn,resource,types
torch.set_num_threads(1);torch.set_num_interop_threads(1)
def vendor():
    pkg=types.ModuleType('models');pkg.__path__=[];sys.modules['models']=pkg
    # Only the sampler type hint is imported from utils; the sampler itself is supplied below.
    stub=types.ModuleType('utils.utils');stub.NeighborSampler=Sampler;sys.modules['utils.utils']=stub
    for name in ['modules','TGAT','GraphMixer']:
        p=Path(name+'.py')
        if not p.exists():urllib.request.urlretrieve('https://raw.githubusercontent.com/yule-BUAA/DyGLib/3aacc36b94b8d2d8293d70a74fdf6d39089b4163/models/'+p.name,p)
        assert hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name in Path('upstream.txt').read_text().splitlines()
        mod=types.ModuleType('models.'+name);sys.modules[mod.__name__]=mod
        exec(compile(p.read_bytes(),str(p),'exec'),mod.__dict__)
class Sampler:
    def get_historical_neighbors(self,node_ids,node_interact_times,num_neighbors):
        h=self.h[node_ids,-num_neighbors:]
        return h[:,:,0],(h[:,:,0]>0).astype(int),-h[:,:,1].astype(float)
class Encoder(nn.Module):
    def __init__(self,key):
        super().__init__();self.key=key;self.s=Sampler()
        obj=getattr(sys.modules['models.'+key],key)
        edge=np.zeros((2,8));edge[1]=1
        self.net=obj(np.zeros((1,8)),edge,self.s,time_feat_dim=8,num_layers=1,dropout=.1,**({'num_tokens':12} if key=='GraphMixer' else {}))
        self.out=nn.Sequential(nn.Linear(24,32),nn.ReLU(),nn.Linear(32,1))
    def encode(self,seq,nodes):
        self.s.h=seq;self.net.node_raw_features=nodes
        ids=np.arange(1,len(nodes));zero=np.zeros(len(ids))
        if self.key=='TGAT':return self.net.compute_node_temporal_embeddings(ids,zero,1,12)
        return self.net.compute_node_temporal_embeddings(ids,zero,12,32)
    def score(self,z,i,j):
        return self.out(torch.cat([z[i],z[j],z[i]*z[j]],1)).flatten()
def load(d,k):
    with np.load(f'cache/{d}-{k}.npz') as z:
        i,j,y,X,h=[z[x] for x in ('i','j','y','X','seq')]
    f=np.zeros((len(h),8),dtype='f')
    f[i+1,:4]=np.log1p(X[:,[0,2,4,6]])
    f[:,4:]=np.stack([(h[:,:,1]>0).mean(1),np.log1p(h[:,-1,1]),np.log1p(h[:,:,1].max(1)),np.log1p(h[:,:,1].mean(1))],1)
    return i,j,y,X,h,torch.from_numpy(f)
def sample(a,seed):
    rng=np.random.default_rng(seed);result=[]
    for i,j,y,X,h,nodes in a:
        pos=np.where(y)[0];neg=np.where(~y)[0];m=min(len(pos),4096)
        take=np.r_[rng.choice(pos,m,False),rng.choice(neg,min(4*m,len(neg)),False)]
        result.append((i[take],j[take],torch.from_numpy(y[take].astype('f')),X[take],h,nodes))
    return result
def feats(X):
    return torch.from_numpy(np.log1p(X[:,[ *range(24),26,27,28,24,29]]))
def fit(d,seed,sub):
    torch.manual_seed(1024+seed)
    start=time.perf_counter()
    x=torch.cat([feats(a[3]) for a in sub]);y=torch.cat([a[2] for a in sub])
    mu=x.mean(0);sd=x.std(0).clamp(min=.05)
    def normal(x):return ((x-mu)/sd).clamp(-6,6)
    def net(dim):return nn.Sequential(nn.Linear(dim,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
    models=nn.ModuleDict({**{k:net(c) for k,c in [('Base',15),('Control',21),('Shared',29)]},**{m:Encoder(m) for m in ['TGAT','GraphMixer']}})
    x=normal(x);mid=x.clone()
    for p,q in [(27,21),(28,24)]:mid[:,p]=((torch.log1p(torch.tensor(np.concatenate([s[3][:,[21,26][p-27]] for s in sub])))-mu[p])/sd[p]).clamp(-6,6)
    opt=torch.optim.AdamW(models.parameters(),lr=.009,weight_decay=.001)
    loss=nn.BCEWithLogitsLoss();trace=[]
    for epoch in range(32):
        opt.zero_grad()
        ls=[loss(models[m](x[:,:c]).flatten(),y) for m,c in [('Base',15),('Control',21)]]
        ls.append(.5*(loss(models.Shared(x).flatten(),y)+loss(models.Shared(mid).flatten(),y)))
        for m in ['TGAT','GraphMixer']:
            model=models[m]
            scores=[model.score(model.encode(h,nodes),i,j) for i,j,_,_,h,nodes in sub]
            ls.append(loss(torch.cat(scores),y))
        total=sum(ls);assert torch.isfinite(total);total.backward();opt.step()
        trace.append([float(a.detach()) for a in ls])
    models.eval();elapsed=time.perf_counter()-start
    torch.save(dict(weights=models.state_dict(),mean=mu,sd=sd,loss=trace),f'weights/{d}-{seed}.pt')
    return models,mu,sd,elapsed
@torch.no_grad()
def predict(fitted,obs):
    i,j,y,X,h,nodes=obs
    out=np.empty((len(i),6),dtype='f')
    for models,mu,sd,_ in [fitted]:
        z={m:models[m].encode(h,nodes) for m in ['TGAT','GraphMixer']}
        for at in range(0,len(i),32768):
            sl=slice(at,at+32768);raw=feats(X[sl]);x=((raw-mu)/sd).clamp(-6,6)
            a=[models.Base(x[:,:15]).flatten(),models.Control(x[:,:21]).flatten(),models.Shared(x).flatten()]
            raw[:,27:]=raw[:,[21,24]]
            a.append(models.Shared(((raw-mu)/sd).clamp(-6,6)).flatten())
            a.extend([models[m].score(z[m],i[sl],j[sl]) for m in ['TGAT','GraphMixer']])
            out[sl]=torch.stack(a,1).numpy()
    assert np.isfinite(out).all()
    return out
def run(d):
    for name in ('weights','pred'):Path(name).mkdir(exist_ok=True)
    obs=[load(d,k) for k in (3,4,5)]
    fits=[]
    for s in range(10 if d in DATA else 1):
        fits.append(fit(d,s,sample(obs,s)));print('fit',d,s,fits[-1][-1],flush=True)
    del obs
    for k in range(6,10):
        q=load(d,k)
        for s,model in enumerate(fits):
            start=time.perf_counter();v=predict(model,q);elapsed=time.perf_counter()-start
            np.save(f'pred/{d}-{k}-{s}.npy',v)
            print('score',d,k,s,len(v),elapsed,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
if __name__=='__main__':
    vendor()
    for d in sys.argv[1:] or DATA:run(d)
