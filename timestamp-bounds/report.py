"""Recreate all numeric table bodies and data graphics from the aggregate files."""
import pandas as pd,numpy as np, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
out=Path('display');out.mkdir(exist_ok=True)
def read(name):return pd.read_csv('results/'+name+'.csv')
a=read('means');ds=a.dataset.unique()
short=['Enron','High','Primary','EU','Bills','NDC']
def table(name,rows):
    (out/(name+'.tex')).write_text(''.join(' & '.join(map(str,r))+r' \\'+'\n' for r in rows))
def f(x):return f'{x:.4f}'
m=a.query("pool=='All'").pivot(index='method',columns='dataset',values='N')[ds]
dual=pd.concat([read(d+'-dual').assign(dataset=d) for d in ds])
dual.to_csv('results/dual.csv',index=False)
m.loc['Dual']=dual.query("pool=='All'").N.values
order='Random CN RA Recent HG2 HG3 TGAT Mixer Dual TreeBase TreeMid TreeEvent Base Control Mid Event Global Gate'.split()
table('main',[[i]+list(map(f,m.loc[i])) for i in order])
ind=read('independent').groupby('dataset').sum().loc[ds];c=read('cliques').set_index('dataset').loc[ds]
s=a.query("method=='Event' and pool=='All'").set_index('dataset').loc[ds]
table('data',[[l,c.events[d],c.times[d],s.users[d],s.queries[d],ind.risk[d],ind.positives[d],f(100*ind.uncertain[d]/ind.risk[d])] for l,d in zip(short,ds)])
table('audit',[[l,c.duplicate_events[d],c.recovered[d],c.intersection[d],c.mismatched_times[d],f(100*ind.uncertain_targets[d]/ind.positives[d])] for l,d in zip(short,ds)])
table('extra',[[l]+[f(s.loc[d,z]) for z in 'rr r5 r10 r20 queryN change bound'.split()] for l,d in zip(short,ds)])
b=read('budgets');g=b[b.threshold==.05].set_index('dataset')
table('cap',[[l,f(g.applied[d]),f(g.fallback[d]),f(g.maximum[d]),'%.6f'%g.delta[d]] for l,d in zip(short,ds)])
q=read('diff').query("pool=='All' and against=='Mid'")
table('effects',[[l,i]+['%.6f'%t for t in q.query("dataset==@d and method==@i").iloc[0][['delta','low','high']]] for l,d in zip(short,ds) for i in ['Gate','Event']])
rows=[]
for l,d in zip(short,ds):
    for p in ['Active','Hard','Matched']:
        z=a.query("dataset==@d and pool==@p").set_index('method')
        rows.append([l,p,z.queries.Base]+[f(z.N[i]) for i in ['Base','Control','Mid','Event','Gate']])
table('alt',rows)
log=[r.split() for r in open('results/learn.log')]
rows=[]
for d,l in zip(ds,short):
    fit=[float(r[3]) for r in log if r[:2]==['fit',d]]
    sc=[r for r in log if r[:2]==['score',d]]
    assert len(fit)==10 and len(sc)==40
    rows.append([l,'%.2f'%np.median(fit),'%.2f'%np.median([float(r[5])*1e6/int(r[4]) for r in sc]),int(max(int(r[6]) for r in sc)/1024)])
table('time',rows)
mpl.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#566878','axes.labelcolor':'#233649'})
colors=['#095b78','#ab441d']
def save(name):
    plt.tight_layout();plt.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.05);plt.close()
syn=read('synthetic');syn['kind']=syn.stream.str.split('_').str[0]
fig,axs=plt.subplots(1,2,figsize=(6,2.55))
for ax,v,title in zip(axs,['exact','mae'],['Zero-width fraction','Mean absolute count error']):
    for i,(kind,h) in enumerate(syn.groupby('kind')):
        z=h.groupby('span')[v];x=np.arange(4)
        ax.fill_between(x,z.min().values,z.max().values,alpha=.14,color=colors[i])
        ax.plot(x,z.mean(),['o-','s--'][i],ms=4,color=colors[i],label=kind.capitalize())
    ax.set(xticks=x,xticklabels=z.mean().index,ylabel=title,xlabel='Events per time bin')
    ax.grid(axis='y',alpha=.18)
axs[1].legend(frameon=False)
save('resolution')
fig,axs=plt.subplots(1,2,figsize=(6.2,2.8),sharey=True)
for ax,i in zip(axs,['Gate','Event']):
    z=q[q.method==i].set_index('dataset').loc[ds]
    ax.axvline(0,c='#666666',lw=.85,ls=':')
    for j,row in enumerate(z.itertuples()):
        ax.plot([row.low*1000,row.high*1000],[j]*2,c=colors[j in (1,2)],lw=1.6)
        ax.plot(row.delta*1000,j,'o' if j in (1,2) else 's',ms=4,color=colors[j in (1,2)])
    ax.set(yticks=range(6),yticklabels=short,ylim=(5.6,-.6),xlim=(-3.1,3.1),xticks=[-3,-1.5,0,1.5,3],xlabel=i+' minus Mid (×1000)')
save('contrasts')
fig,axs=plt.subplots(1,2,figsize=(6.4,2.7))
for j,d in enumerate(ds):
    z=b[b.dataset==d];x=np.arange(6)
    for ax,v in zip(axs,['applied','fallback']):
        ax.plot(x,z[v],['o-','s--','^-','x:','d-','v--'][j],ms=4,label=short[j],lw=1.25,color=['#565656','#00765f','#9f4418','#888888','#20427d','#7855a3'][j])
        ax.set(xticks=x,xticklabels=['0','.025','.05','.1','.2','1'],xlabel='Allowed change',ylim=(-.035,.85))
axs[0].set_ylabel('Changed list retained');axs[1].set_ylabel('Fallback fraction')
axs[1].legend(frameon=False,fontsize=7,loc='upper right',ncol=1,handlelength=1.5)
save('budget')
print(s.queries.sum(),ind.sum(),syn.groupby(['kind','span'])[['exact','mae']].mean(),sep='\n')
