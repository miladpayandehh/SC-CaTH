"""Independent reference implementation of the manuscript's core equations.
Not the historical experiment code. See REPRODUCIBILITY.md for choices.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

D=64

def mlp(a,b,h=64): return nn.Sequential(nn.Linear(a,h),nn.ReLU(),nn.Linear(h,b))
def segsum(x,idx,n):
    return x.new_zeros((n,)+x.shape[1:]).index_add(0,idx,x)
def softmax_group(x,idx,n):
    if not len(idx): return x
    expanded=idx.reshape(-1,*([1]*(x.ndim-1))).expand_as(x)
    top=x.new_full((n,)+x.shape[1:],-torch.inf).scatter_reduce(0,expanded,x,reduce='amax',include_self=True)
    ex=(x-top[idx]).exp()
    return ex/segsum(ex,idx,n)[idx].clamp_min(1e-12)

class Sprecher(nn.Module):
    def __init__(self,a,b,g=16,q=8,r=4):
        super().__init__(); self.g=g
        self.c=nn.Parameter(torch.randn(g)/math.sqrt(g)*.1); self.d=nn.Parameter(torch.randn(g)/math.sqrt(g)*.1)
        self.mix=nn.Parameter(torch.full((a,),1/a)); self.eta=nn.Parameter(torch.linspace(-.5,.5,q)); self.bias=nn.Parameter(torch.zeros(q)); self.zeta=nn.Parameter(torch.zeros(b)); self.gate=nn.Parameter(torch.tensor(-6.))
        self.U=nn.Parameter(torch.randn(b,r)*.05); self.V=nn.Parameter(torch.randn(a,r)*.05)
        self.register_buffer('knots',torch.linspace(-3,3,g))
    def spline(self,x,c):
        # Degree-one cardinal B-spline, bounded-domain input with clamped continuation.
        z=x.clamp(-3,3).unsqueeze(-1); basis=(1-(z-self.knots).abs()/(6/(self.g-1))).clamp_min(0)
        return basis@c
    def forward(self,x):
        s=(self.spline(x.unsqueeze(-2)+self.eta[:,None],self.c)*self.mix).sum(-1)+self.bias
        return self.spline(s.unsqueeze(-1)+self.zeta,self.d).sum(-2)+self.gate.sigmoid()*((x@self.V)@self.U.T)

class GraphLayer(nn.Module):
    def __init__(self,nrel,d=D,heads=4):
        super().__init__(); self.d=d; self.heads=heads; self.h=d//heads
        self.q=nn.Parameter(torch.empty(nrel,d,d)); self.k=nn.Parameter(torch.empty(nrel,d,d)); self.v=nn.Parameter(torch.empty(nrel,d,d))
        for p in (self.q,self.k,self.v): nn.init.xavier_uniform_(p)
        self.rb=nn.Parameter(torch.zeros(nrel,heads)); self.time=nn.Linear(16,heads,bias=False); self.career=nn.Parameter(torch.zeros(nrel,4,heads))
        self.member=mlp(d,1); self.edge=mlp(2*d,1); self.w1=nn.Linear(d,d,bias=False); self.w2=nn.Linear(d,d,bias=False); self.ff=Sprecher(d,d); self.norm=nn.LayerNorm(d)
    def project(self,h,idx,rel,p):
        # Group by relation instead of materializing E*d*d matrices.
        out=h.new_zeros((len(idx),self.d))
        for r in range(p.shape[0]):
            at=torch.where(rel==r)[0]
            if len(at): out=out.index_copy(0,at,h[idx[at]]@p[r])
        return out.reshape(-1,self.heads,self.h)
    def forward(self,h,s,cache=None,gate=None):
        dst,src,rel=s['dst'],s['src'],s['rel']; ni,ei=s['inc_n'],s['inc_e']; ne=len(s['flags']); n=len(h)
        if cache is None:
            q=self.project(h,dst,rel,self.q); k=self.project(h,src,rel,self.k)
            logit=(q*k).sum(-1)/math.sqrt(self.h)+self.rb[rel]+self.time(s['phi'])+(s['psi'].unsqueeze(-1)*self.career[rel]).sum(1)
            # Normalize over neighbors of a receiver within each relation type.
            alpha=softmax_group(logit,dst*self.q.shape[0]+rel,n*self.q.shape[0]); gamma=softmax_group(self.member(h[ni]).squeeze(-1),ei,ne)
            e=segsum(gamma[:,None]*h[ni],ei,ne); a=softmax_group(self.edge(torch.cat([h[ni],e[ei]],-1)).squeeze(-1),ni,n)
            cache=(alpha,gamma,a)
        else:
            alpha,gamma,a=cache; e=segsum(gamma[:,None]*h[ni],ei,ne)
        msg=segsum((alpha.unsqueeze(-1)*self.project(h,src,rel,self.v)).reshape(-1,self.d),dst,n)
        coeff=a if gate is None else a*(1-gate[ei])
        hm=segsum(coeff[:,None]*e[ei],ni,n)
        r=h+self.w1(msg)+self.w2(hm)
        return self.norm(r+self.ff(r)),cache

def kmeans(x,k,seed=42,iterations=15):
    # Deterministic initialization and empty-cluster retention.
    gen=torch.Generator(device=x.device).manual_seed(seed); k=min(k,len(x)); centers=x[torch.randperm(len(x),generator=gen,device=x.device)[:k]].clone()
    for _ in range(iterations):
        idx=torch.cdist(x,centers).argmin(-1); count=torch.bincount(idx,minlength=k); new=segsum(x,idx,k)/count.clamp_min(1)[:,None]; centers=torch.where(count[:,None]>0,new,centers)
    return centers,idx

class SCaTH(nn.Module):
    def __init__(self,nrel,nprof,seed=42,d=D):
        super().__init__(); self.seed=seed; self.d=d
        self.emb=nn.Embedding(8192,d,padding_idx=0); self.prof=mlp(nprof*d+1,d); self.sem=mlp(1152,d); self.delta=nn.Linear(1,d,bias=False); self.times=nn.Linear(2,d); self.gru=nn.GRU(d,d,batch_first=True)
        self.layers=nn.ModuleList([GraphLayer(nrel,d) for _ in range(2)]); self.fuse=mlp(4*d,4); self.sc=mlp(4*d,d); self.proto_sc=nn.Linear(d,d,bias=False)
        self.comp=mlp(3*d,1); self.qsc=mlp(3*d,1); self.mut=mlp(2,1,16); self.omega=nn.Parameter(torch.zeros(4)); self.head=Sprecher(4,1); self.rho=nn.Parameter(torch.tensor(math.log(math.expm1(.05)))); self.bp=nn.Parameter(torch.tensor(0.)); self.dropout=nn.Dropout(.1)
    def individual(self,s,sem):
        p=self.prof(torch.cat([self.emb(s['profile']).flatten(1),s['experience']],1)); q=self.sem(sem); dev=p.device
        # Pack only observed events. Never read uncensored duration_months.
        observed=[i for i,x in enumerate(s['seq']) if x]; sequences=[]
        for i in observed:
            records=s['seq'][i]; tokens=[x[0] for x in records]; width=max(map(len,tokens)); ids=torch.tensor([x+[0]*(width-len(x)) for x in tokens],device=dev)
            tm=p.new_tensor([x[1] for x in records]); sequences.append(self.emb(ids).sum(1)+self.times(tm[:,:2])+self.delta(tm[:,2:]))
        c=p.new_zeros(p.shape)
        if observed:
            packed=nn.utils.rnn.pack_sequence(sequences,enforce_sorted=False); _,last=self.gru(packed); c=c.index_copy(0,torch.tensor(observed,device=dev),last[0])
        # Empty-event fallback: training profiles with known career histories only.
        eligible=[i for i in s['warm'].tolist() if s['seq'][i]]; missing=[i for i,x in enumerate(s['seq']) if not x]
        if missing:
            if not eligible: raise ValueError('No observed training career history at cutoff; cannot construct career fallback')
            with torch.no_grad():
                pc,idx=kmeans(p[eligible].detach(),128,self.seed); counts=torch.bincount(idx,minlength=len(pc)); cc=segsum(c[eligible].detach(),idx,len(pc))/counts.clamp_min(1)[:,None]
                valid=counts>0; nearest=torch.cdist(p[missing],pc[valid]).argmin(-1); fallback=cc[valid][nearest]
            c=c.index_copy(0,torch.tensor(missing,device=dev),fallback)
        return p,q,c
    def graph(self,s,views,cache=None,gate=None):
        p,q,c=views; h=torch.cat([(p+q+c)/3,self.emb(s['node_tokens'][s['n']:])],0); caches=[]
        for i,layer in enumerate(self.layers):
            h,a=layer(h,s,None if cache is None else cache[i],gate); caches.append(a)
        return h[:s['n']],caches
    def fused(self,views,hg,mask):
        v=torch.stack((*views,hg),1); flat=v.flatten(1); z=(self.fuse(flat).softmax(-1).unsqueeze(-1)*v).sum(1)*mask; return z,flat
    def prepare(self,s,sem,bank=None):
        views=self.individual(s,sem); h,cache=self.graph(s,views)
        # Identical feature dropout mask for factual and gated paths.
        mask=self.dropout(torch.ones_like(h)); z,flat=self.fused(views,h,mask)
        if bank is None:
            with torch.no_grad(): bank,_=kmeans(z[s['warm']].detach(),128,self.seed)
        return views,cache,mask,z,flat,bank
    def adjusted(self,s,z,flat,bank):
        weights,ix=(F.normalize(z,dim=-1)@F.normalize(bank,dim=-1).T).topk(min(8,len(bank)),dim=-1)
        proto=(bank[ix]*(weights/.1).softmax(-1).unsqueeze(-1)).sum(1); w=(-F.softplus(self.bp)*s['degree']).exp().unsqueeze(1)
        bar=w*proto+(1-w)*z; return bar,self.sc(flat)+self.proto_sc(bar-z)
    @staticmethod
    def sym(a,b): return torch.cat([a+b,a*b,(a-b).abs()],-1)
    def mutual(self,s,u,vs):
        a=s['neighbors'][u]; js=[]; dts=[]; ids=[]
        for i,v in enumerate(vs):
            b=s['neighbors'][v]; shared=a.keys()&b.keys(); js.append(len(shared)/(len(a.keys()|b.keys())+1e-8))
            for k in sorted(shared): ids.append(i); dts.append((s['t']-max(a[k],b[k])).total_seconds()/(86400*30.4375))
        dev=self.rho.device; j=self.rho.new_tensor(js); temp=segsum((-F.softplus(self.rho)*self.rho.new_tensor(dts)).exp(),torch.tensor(ids,dtype=torch.long,device=dev),len(vs))
        return self.mut(torch.stack([j,temp],-1)).sigmoid().squeeze(-1)
    def score(self,s,z,flat,bank,u,vs,mut):
        bar,sc=self.adjusted(s,z,flat,bank); ix=torch.as_tensor(vs,device=bar.device,dtype=torch.long); a=bar[u].expand(len(vs),-1); b=bar[ix]; c=sc[u].expand_as(b); d=sc[ix]
        sim=(1+F.cosine_similarity(a,b,eps=1e-8))*.5
        f=torch.stack([sim,self.comp(self.sym(a,b)).sigmoid().squeeze(-1),mut,self.qsc(self.sym(c,d)).sigmoid().squeeze(-1)],-1)
        return self.head(f*self.omega.softmax(0)).sigmoid().squeeze(-1)
    def gated(self,s,prepared,u,vs,mut,gate=None):
        views,cache,mask,z,flat,bank=prepared; h,_=self.graph(s,views,cache,s['flags'] if gate is None else gate); gz,gflat=self.fused(views,h,mask); return self.score(s,gz,gflat,bank,u,vs,mut)
    def query(self,s,prepared,u,vs,kcf=50,all_sensitivity=False):
        _,_,_,z,flat,bank=prepared; mut=self.mutual(s,u,vs); base=self.score(s,z,flat,bank,u,vs,mut); selected=base.detach().topk(min(kcf,len(vs))).indices
        if all_sensitivity: selected=torch.arange(len(vs),device=base.device)
        if len(selected):
            local=[vs[i] for i in selected.tolist()]; gated=self.gated(s,prepared,u,local,mut[selected]); delta=base.new_zeros(base.shape).index_copy(0,selected,base[selected]-gated)
        else: delta=torch.zeros_like(base)
        raw=base+torch.tanh(delta.detach()/.05)-.01*torch.log1p(s['degree'][vs]); return raw,base,delta,selected
    def loss(self,s,prepared,u,vs):
        raw,_,delta,_=self.query(s,prepared,u,vs,all_sensitivity=True)
        bpr=F.softplus(-(raw[0]-raw[1:])).sum(); aux=F.relu(.02-delta[0])+F.relu(.02+delta[1:]).mean(); return bpr+.5*aux
