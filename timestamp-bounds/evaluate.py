from prepare import DATA,np,Path,time,sys
import ctypes as ct,csv
lib=ct.CDLL('./order.so');ev=lib.evaluate;ev.argtypes=[ct.c_int]+[ct.c_void_p]*9;ev.restype=None
D=1/np.log2(np.arange(2,12));Z=np.cumsum(D)
def cert(a,b):
    # Exact worst possible gain over all nonempty binary relevance sets, all cardinalities.
    old={x:d for x,d in zip(a,D) if x>=0}
    diff=sorted((d-old.get(x,0.) for x,d in zip(b,D) if x>=0),reverse=True)
    return max([0.]+list(np.cumsum(diff)/Z[:len(diff)]))
def design(d,k):
    z=np.load(f'cache/{d}-{k}.npz')
    i,j,y,x=z['i'],z['j'],z['y'],z['X']
    tie=np.random.default_rng(719+k).random(len(i))
    active=x[:,5]>0;bins=(i.astype('int64')*128+np.floor(np.log2(1+x[:,5])).astype('int64'))
    # Outcome-dependent matched diagnostic; only negatives are filtered.
    modes={'All':np.ones(len(i),bool),'Active':active,'Hard':active&(x[:,8]>0),'Matched':np.isin(bins,bins[y])}
    return i,j,y,x,tie,modes
def layout(i,j,y,x,tie,mask):
    idx=np.flatnonzero(mask&np.isin(i,i[y&mask])).astype('i')
    u,l,num=np.unique(i[idx],return_index=True,return_counts=True)
    ends=np.r_[l,len(idx)].astype('i');pos=idx[y[idx]]
    denom=np.add.reduceat(y[idx].astype(int),l)
    def rank(s):
        s=np.ascontiguousarray(s,'f');stats=np.zeros((len(u),6));r=np.zeros(len(i),'i');top=np.full((len(u),10),-1,'i')
        assert np.isfinite(s).all()
        ev(len(u),*[v.ctypes.data for v in (ends,idx,s,tie,y,j,r,top,stats)])
        return stats[:,:5],r[pos].astype('uint16'),top
    return u,num,denom,pos,x[idx[l],4],rank
def run(d):
    out=Path('records');out.mkdir(exist_ok=True)
    valid=[];choice={};report=[];perf=[]
    for k in range(6,10):
        i,j,y,x,tie,modes=design(d,k)
        designs={m:layout(i,j,y,x,tie,v) for m,v in modes.items() if k>6 or m=='All'}
        if k>6:
            tree=np.load(f'pred/{d}-{k}-trees.npy');diff=np.load(f'pred/{d}-{k}-diff.npy')
            for m,(u,num,den,pos,rec,rank) in designs.items():
                report.append([k,m,len(u),num.sum(),den.sum(),np.sum((x[pos,22]+x[pos,27])>0)])
                np.savez_compressed(out/f'{d}-{k}-{m}-queries',anchor=u,size=num,positives=den,targets=j[pos],degree=x[pos,0],recent=rec)
            np.savez_compressed(out/f'{d}-{k}-pool',i=i,j=j,y=y,**modes)
        for seed in range(10):
            p=np.load(f'pred/{d}-{k}-{seed}.npy')
            if k==6:
                u,num,den,pos,rec,rank=designs['All'];th=np.median(rec)
                base,_,t0=rank(p[:,3]);v=[]
                for w in [0,.5,1]:
                    s=p[:,3] if w==0 else (p[:,2] if w==1 else (p[:,2]+p[:,3])/2)
                    metric,_,t=rank(s)
                    c=np.array([cert(a,b) for a,b in zip(t0,t)])
                    v.append(metric[:,0]-.05*c)
                v=np.stack(v,1);g=rec>th
                sel=[np.argmax(v[group].mean(0))*.5 if group.any() else 0. for group in [~g,g,np.ones(len(u),bool)]]
                choice[seed]=(th,*sel)
                valid.append([seed,th,*sel,*v.mean(0)]);continue
            th,a,b,globalw=choice[seed]
            def blend(w):return np.where(w==0,p[:,3],np.where(w==1,p[:,2],(p[:,2]+p[:,3])/2))
            S=dict(Base=p[:,0],Control=p[:,1],Event=p[:,2],Mid=p[:,3],TGAT=p[:,4],Mixer=p[:,5],Gate=blend(np.where(x[:,4]>th,b,a)),Global=blend(np.asarray(globalw)))
            if seed==0:S.update(TreeBase=tree[:,0],TreeMid=tree[:,1],TreeEvent=tree[:,2],CN=x[:,8],RA=x[:,10],Recent=x[:,12],HG2=diff[:,0],HG3=diff[:,1],Random=np.zeros(len(i)))
            for m,(u,num,den,pos,rec,rank) in designs.items():
                tm=time.perf_counter()
                results={name:rank(score) for name,score in S.items()}
                fixed=results['Mid'][2];bounds={}
                for name in ('Event','Gate','Global'):
                    new=results[name][2]
                    bounds[name]=np.array([[cert(a,b),cert(b,a)] if not np.array_equal(a,b) else [0.,0.] for a,b in zip(fixed,new)])
                    dlt=results[name][0][:,0]-results['Mid'][0][:,0]
                    assert (dlt<=bounds[name][:,0]+1e-9).all() and (-dlt<=bounds[name][:,1]+1e-9).all()
                np.savez_compressed(out/f'{d}-{k}-{m}-{seed}',models=list(S),stats=np.stack([r[0] for r in results.values()]),ranks=np.stack([r[1] for r in results.values()]),top=np.stack([r[2] for r in results.values()]).astype('int16'),**bounds)
                perf.append([k,m,seed,time.perf_counter()-tm])
        print(d,k,flush=True)
    for nm,h,rows in [('selection','seed median low high global val0 val05 val1',valid),('pools','fold pool queries candidates positives ambiguous_positive',report),('timing','fold pool seed seconds',perf)]:
        with open(f'results/{d}-{nm}.csv','w') as f:
            w=csv.writer(f);w.writerow(h.split());w.writerows(rows)
if __name__=='__main__':
    for d in sys.argv[1:] or DATA:
        while not (Path(f'pred/{d}-9-9.npy').exists() and Path(f'pred/{d}-9-trees.npy').exists()):time.sleep(3)
        time.sleep(1);run(d)
