"""Cross the anchor bootstrap with a shared resampling of the fitted seeds."""
from analysis import *
rows=[]
for d in real:
    r=pd.read_csv(out/(d+'.csv.gz'),usecols=['anchor','fold','seed','model','ndcg'])
    g=r.pivot(index=['anchor','fold','seed'],columns='model',values='ndcg')
    for ref in ['Control','Pair']:
        diff=(g.Full-g[ref]).dropna().unstack('seed')
        assert diff.shape[1]==5 and diff.notna().all().all()
        counts=diff.groupby(level='anchor').size().to_numpy()
        scores=diff.groupby(level='anchor').sum().to_numpy()
        rng=np.random.default_rng(7712)
        draws=[]
        for b in range(100):
            ix=rng.integers(len(counts),size=(100,len(counts)))
            fit=rng.integers(5,size=(100,5))
            boot=scores[ix].sum(1)/counts[ix].sum(1)[:,None]
            draws.extend(np.take_along_axis(boot,fit,axis=1).mean(1))
        rows.append([d,ref,diff.mean().mean(),diff.mean().min(),diff.mean().max(),*np.quantile(draws,[.025,.975])])
pd.DataFrame(rows,columns='dataset reference difference seed_min seed_max low high'.split()).to_csv(out/'crossed.csv',index=False)
