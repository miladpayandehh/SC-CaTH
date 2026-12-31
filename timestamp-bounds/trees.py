from prepare import *
from sklearn.ensemble import HistGradientBoostingClassifier
import pickle
def run(d):
    t,e,n=source(d)
    sizes=[len(v) for v in e]
    for k in range(3,10):
        path=Path(f'cache/{d}-{k}.npz')
        while not path.exists():time.sleep(5)
        time.sleep(.5)
        z=np.load(path);a=z['meta'][2];i=z['i'];j=z['j'];h=H(e[:a],n)
        # Normalized hypergraph propagation, including self-mass.
        inv=1/np.sqrt(np.maximum(1,h.sum(0).A1))
        P=(h.T@h.multiply(1/np.asarray(sizes[:a])[:,None])).toarray()*inv[:,None]*inv[None,:]
        P2=P@P;P3=P2@P
        if k>=6:np.save(f'pred/{d}-{k}-diff.npy',np.stack([P2[i,j],P3[i,j]],1).astype('f'))
    x=[];y=[];rng=np.random.default_rng(901)
    for k in range(3,6):
        z=np.load(f'cache/{d}-{k}.npz');b=z['y'];pos=np.flatnonzero(b);neg=np.flatnonzero(~b)
        take=np.r_[pos,rng.choice(neg,min(4*len(pos),len(neg)),False)]
        x.append(z['X'][take]);y.append(b[take])
    x=np.vstack(x);y=np.hstack(y)
    cols=[list(range(15)),list(range(24))+[26,27,28],list(range(31))]
    fits=[]
    for c in cols:
        clf=HistGradientBoostingClassifier(learning_rate=.09,max_iter=60,max_leaf_nodes=15,early_stopping=False,random_state=901).fit(x[:,c],y)
        fits.append(clf)
    for k in range(6,10):
        z=np.load(f'cache/{d}-{k}.npz');X=z['X'];i=z['i'];b=z['y'];mask=np.isin(i,i[b])
        out=np.zeros((len(X),3),'f')
        for ids in np.array_split(np.where(mask)[0],max(len(X)//50000,1)):
            for g,c in enumerate(cols):out[ids,g]=fits[g].decision_function(X[ids][:,c])
        np.save(f'pred/{d}-{k}-trees.npy',out)
    print(d,len(y),flush=True)
if __name__=='__main__':
    for d in DATA:run(d)
