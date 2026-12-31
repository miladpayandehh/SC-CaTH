"""Build the manuscript's numerical tables and vector plots from checked summaries."""
from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
p=Path('manuscript');p.mkdir(exist_ok=True)
def csv(n):return pd.read_csv('results/'+n+'.csv')
names=['email-Enron','email-Eu','congress-bills']; short=['Enron','EU','Congress']
def tex(name,rows):
    (p/(name+'.tex')).write_text('\n'.join(' & '.join(str(c) for c in row)+r' \\' for row in rows)+'\n')
order=['Random','Degree','Recent','CN','Jaccard','AA','RA','WRA','Recent2','JointCount','WalkRA','DecayRA','WalkPPR','DecayPPR','Pair','Control','Joint','Full','MLPpair','MLP']
labels=['Random','Degree','Recent strength','Common neighbours','Jaccard','Adamic--Adar','Resource allocation','Weighted allocation','Recent two-step','Joint count','Size-adjusted allocation','Decayed allocation','Size-adjusted PageRank','Decayed PageRank','Base','Control','Joint','Full','MLP Control','MLP Full']
z=csv('summary').set_index(['dataset','model'])
rows=[]
for i,(m,l) in enumerate(zip(order,labels)):
    rows.append([((r'\midrule ' if i in [14,18] else '')+l)]+[f'{z.loc[(d,m),metric]:.4f}' for d in names for metric in ['ndcg','recall']])
tex('performance',rows)
c=csv('contrasts')
def contrast(m):
    return c.loc[(c.model=='Full')&(c.reference==m)].set_index('dataset').loc[names]
f=contrast('Control')
tex('inference',[[n,int(a.anchors),f'\u0024{a["diff"]:+.4f}\u0024',f'\u0024[{a.low:+.4f},{a.high:+.4f}]\u0024',f'{a.holm:.4f}'] for n,(_,a) in zip(short,f.iterrows())])
syn=csv('simulation'); syn['delta']=syn.Full-syn.Control
tex('synthetic',[[m.title(),f'{b.Control.mean():.4f}',f'{b.Full.mean():.4f}',f'\u0024{b.delta.mean():+.4f}\u0024',f'{b.delta.std():.4f}',int((b.delta>0).sum())] for m,b in syn.groupby('regime')])
g=csv('degree')
rows=[]
for d,n in zip(names,short):
    for s in ['1-10','11+']:
        r=g[(g.dataset==d)&(g.stratum==s)].set_index('model')
        if len(r):rows.append([n,s.replace('-','--'),int(r.loc['Full','n']),*[f'{r.loc[m,"ndcg"]:.4f}' for m in ['Pair','Control','Full']]])
tex('support',rows)
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False})
colors=['#115A77','#AB4D18','#327E62']
fig,ax=plt.subplots(1,2,figsize=(7.05,2.75),sharey=True,layout='constrained')
for j,ref in enumerate(['Control','Pair']):
    a=ax[j]; w=contrast(ref); a.axvline(0,color='#475569',lw=.85,ls='--')
    for r,d in enumerate(names):
        row=w.loc[d]; a.plot([row.low,row.high],[2-r]*2,c=colors[r],lw=2.3)
        a.plot(row['diff'],2-r,'o',mec='white',ms=7,color=colors[r])
    a.set_yticks([2,1,0],short);a.set_ylim(-.5,2.5);a.set_xlim(-.022,.021);a.set_xticks([-.02,-.01,0,.01,.02])
    a.set_title('Full minus '+('Base' if j else ref),weight='bold',fontsize=10)
    a.set_xlabel('Difference in NDCG@10');a.grid(axis='y',color='#e1e6ec');a.set_axisbelow(True)
fig.savefig(p/'contrasts.pdf');plt.close(fig)
fig,ax=plt.subplots(1,3,figsize=(7.1,2.8),layout='constrained',sharey=True)
for j,(d,n) in enumerate(zip(names,short)):
    a=ax[j];a.axhline(0,color='#475569',ls='--',lw=.9)
    for idx,(key,xlabel) in enumerate([('folds','Window'),('seeds','Seed')]):
        field='fold' if idx==0 else 'seed'
        b=csv(key);b=b[b.dataset==d].pivot(index=field,columns='model',values='ndcg')
        delta=(b.Full-b.Control).dropna()
        xx=np.arange(len(delta))+([0,4][idx])
        a.scatter(xx,delta,color=colors[j],marker=['o','s'][idx],s=24)
    a.set_xticks([1,6],['Window','Seed']);a.set_title(n,weight='bold',fontsize=10)
    a.grid(axis='y',color='#e1e6ec');a.set_axisbelow(True)
    if not j:a.set_ylabel('Full minus Control')
fig.savefig(p/'variation.pdf');plt.close(fig)
