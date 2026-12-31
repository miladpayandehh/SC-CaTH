from prepare import *
import pandas as pd
P=Path('records')
def results(d):
    runs=[]
    for k in (7,8,9):
        q=np.load(P/f'{d}-{k}-All-queries.npz')
        for s in range(10):
            f=np.load(P/f'{d}-{k}-All-{s}.npz')
            ids=list(f['models']);mask=f['Event'].max(axis=1)
            diff=f['stats'][ids.index('Event'),:,0]-f['stats'][ids.index('Mid'),:,0]
            assert (abs(diff)<=mask+1e-10).all()
            for t in (0,.025,.05,.1,.2,1.):
                accept=mask<=t
                z=np.where(accept,diff,0)
                runs.append(pd.DataFrame(dict(anchor=q['anchor'],fold=k,seed=s,threshold=t,applied=(accept&(mask>0)),fallback=~accept,delta=z,worst=abs(z))))
    b=pd.concat(runs)
    a=b.groupby(['threshold','anchor'])[['delta','applied','fallback']].mean().groupby(level=0).mean()
    a['maximum']=b.groupby('threshold').worst.max()
    return a.reset_index().assign(dataset=d)
if __name__=='__main__':pd.concat([results(d) for d in DATA]).to_csv('results/budgets.csv',index=False)
