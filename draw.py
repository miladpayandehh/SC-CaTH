from pathlib import Path
import numpy as np,pandas as pd,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':8.6,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'axes.edgecolor':'#42576a','axes.labelcolor':'#16304a','text.color':'#16304a','legend.frameon':False,'lines.linewidth':1.6,'lines.markersize':4.5})
C=['#006f71','#a54218','#274984','#7d548e','#738392']
D=['ACL','EMNLP','RFC']
def load(k):return pd.read_csv('tables/'+k+'.csv')
def save(i):
 plt.savefig('Fig%d.pdf'%i,bbox_inches='tight',pad_inches=.055,dpi=600);plt.close()
def arch():
 fig,ax=plt.subplots(figsize=(6.55,6.05));ax.set(xlim=(0,12),ylim=(0,12));ax.axis('off')
 def box(x,y,w,h,title,body,c):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.04,rounding_size=0.1',facecolor=c+'0d',edgecolor=c,lw=1))
    ax.text(x,y+.22,title,ha='center',va='center',fontsize=8.7,weight='bold',color=c)
    ax.text(x,y-.19,body,ha='center',va='center',fontsize=7.9)
 def arrow(x,y,X,Y):ax.annotate('',(X,Y),(x,y),arrowprops=dict(arrowstyle='-|>',lw=1,color='#486173',shrinkA=0,shrinkB=1))
 box(6,11.3,11.6,1.15,'Historical record at the start of year t','Year  •  title tokens  •  contributor set     |     exclude all documents from t onwards',C[2])
 for x,title,body,c in [(3,'Document profiles','Activity and recency  •  three cosines',C[0]),(9,'Collaboration history','Time decay  •  walks  •  team counts',C[1])]:
    arrow(x,10.67,x,10.03);box(x,9.35,5.53,1.22,title,body,c)
    arrow(x,8.69,x,8.08)
 box(6,7.39,11.6,1.22,'Eligible ordered pairs and 24 features','Active roster  •  remove self and prior partners  •  add two neighbour profile similarities',C[2])
 for i,(x,title,body) in enumerate([(2,'Profile expert','11 inputs   →   p'),(6,'Graph expert','19 inputs   →   r'),(10,'Joint expert','24 inputs   →   b')]):
    arrow(x,6.72,x,6.1);box(x,5.4,3.53,1.25,title,body,C[i]);arrow(x,4.7,x,4.12)
 box(6,3.44,11.6,1.22,'History gate and score','6 anchor signals   →   12 hidden units   →   3 softmax weights     |     s = g₁ p + g₂ r + g₃ b',C[2])
 for x,title,body,c in [(3,'Training','Four binary losses  •  AdamW',C[1]),(9,'Evaluation','Full lists  •  paired change bound',C[0])]:
    arrow(x,2.78,x,2.11);box(x,1.43,5.53,1.23,title,body,c)
 ax.text(6,.23,'Each scoring expert uses 32 and 16 hidden units with SiLU activations.',ha='center',fontsize=8)
 save(1)
def panels(ylabel,h=2.35):
 fig,aa=plt.subplots(1,3,figsize=(6.65,h),sharey=True,layout='constrained')
 for j,ax in enumerate(aa):
    ax.set_title(D[j],fontsize=9,weight='bold')
    ax.grid(axis='y',alpha=.22)
 aa[0].set_ylabel(ylabel)
 return fig,aa
def legend(fig,axes,n):
 h,l=axes[0].get_legend_handles_labels()
 fig.legend(h,l,loc='lower center',bbox_to_anchor=(.5,-.165),ncol=n,fontsize=8)
def line(ax,x,y,i,label):
 ax.plot(x,y,marker=['o','s','^','D','x'][i],ls=['-','--','-.',':','--'][i],c=C[i],label=label)
def single(x):return x.iloc[0] if len(x)==1 else (_ for _ in ()).throw(ValueError('Nonunique row'))
def table(name,rows):
 def cell(v):
    if isinstance(v,(float,np.floating)):return f'{v:.4f}'
    return str(v)
 def row(r):
    return ' & '.join(r'\textbf{'+cell(v)+'}' if r[0]=='CaTH' or v=='CaTH' else cell(v) for v in r)+r' \\'
 Path('tables/'+name+'.tex').write_text('\n'.join(row(r) for r in rows)+'\n')
def bold(x):return r'\textbf{'+f'{x:.4f}'+'}'
def report():
 h=load("sensitivity")
 table("sensitivity",[[row.d,row.feature,bold(row.N) if row.feature=="Full" else row.N,row.changed,row.loss] for row in h.itertuples()])
 a=load('metrics');g=load('gates');b=load('effects');e=load('entry');c=load('caps');p=load('pools');s=load('simulation');m=load('masks');v=load('years');r=load('seeds');t=load('latency')
 dat=pd.read_csv('snapshot.log',sep=' ',names='d docs terms people single total'.split())
 table('data',[[z.d,z.docs,z.people,z.single,z.total,z.terms] for z in dat.itertuples()])
 sizes=[];clock=[]
 for d in D:
    for z in Path(d+'.log').read_text().splitlines():
        _,year,f,h,V,q,Q,n,y,_,x1,x2,_=z.split()
        if int(year)>=2022 and f=='100':
            sizes.append([d,year,h,V,q,Q,n,y]);clock.append([d,int(year),int(V),int(q),int(n),float(x1)+float(x2)])
 table('split',sizes)
 methods='Random Activity Recent Text Decay Last CN RA Weighted Walk2 Walk3 Transfer Logit Tree TextTree TGAT GraphMixer NCN Profile Graph Joint Flat NoTeam Equal CaTH'.split()
 def sub(d,k='All'):return a[(a.d==d)&(a['set']==k)].set_index('m')
 table('all',[[i]+[sub(d).N[i] for d in D]+[sub(d).R10[i] for d in D] for i in methods])
 table('secondary',[[i,d]+list(sub(d).loc[i,['RR','R5','R10','R20','query']]) for d in D for i in ['Graph','Flat','Walk3','CaTH']])
 table('cold',[[d,k,int(sub(d,k).A.CaTH),int(sub(d,k).Q.CaTH)]+[sub(d,k).N[i] for i in ['Graph','Profile','Walk3','Flat']]+[bold(sub(d,k).N.CaTH)] for d in D for k in ['One','Few','Many']])
 table('entry',[[z.data,z.queries,z.positives,z.uniform,z.popular] for z in e.itertuples()])
 table('effect',[[z.d,z.group,z.against,z.delta,z.low,z.high,'%.4f'%z.adjusted if pd.notnull(z.adjusted) else 'n/a'] for z in b.itertuples() if (z.group=='One' and z.against in ['Graph','Flat','Walk3']) or (z.group=='All' and z.against in ['Graph','Flat','Equal'])])
 table('weights',[[z.d,'One' if z.low else 'More',z.profile,z.graph,z.joint] for z in g.query("f==100").itertuples()])
 table('caps',[[z.d,z.rho,z.changed,z.fallback,z.maximum,'%.6f'%z.delta] for z in c.itertuples() if z.rho in (.1,.2,.4,1)])
 table('trial',[[i]+[f'{z:.4f}' for d in D for z in (r[(r.d==d)&(r.m==i)].N.min(),r[(r.d==d)&(r.m==i)].N.max())] for i in ['TGAT','GraphMixer','NCN','Graph','Profile','Joint','Flat','Equal','NoTeam','CaTH']])
 table('synth',[[i]+[z for kind in ('aligned','uniform') for z in (s[(s.kind==kind)&(s.m==i)].N.mean(),s[(s.kind==kind)&(s.m==i)].N.std())] for i in ['Random','Decay','Walk3','Profile','Graph','Flat','Equal','CaTH']])
 table('pool',[[d,k,int(x.queries['CaTH']),x.N.Graph,x.N.Flat,x.N.Walk3,bold(x.N.CaTH)] for d in D for k in ['100','Active','Hard','Matched'] for x in [p[(p.d==d)&(p.f==k)].set_index('m')]])
 rows=[]
 for d in D:
    for f in (25,50,100):
        z=m[(m.d==d)&(m.f==f)].groupby('m').N if f<100 else p[(p.d==d)&(p.f=='100')].groupby('m').N
        rows.append([d,f,z.mean().Graph,z.mean().Profile,z.mean().Flat,bold(z.mean().CaTH),z.min().CaTH,z.max().CaTH])
 table('thin',rows)
 table('time',[[d,n,round(q.ms.median(),3),round(q.ms.quantile(.9),3)] for (d,n),q in t.groupby(['d','n'])])
 table('year',[[d,y,z.N.Walk3,z.N.Graph,z.N.Profile,z.N.Equal,bold(z.N.CaTH)] for (d,y),q in v.groupby(['d','t']) for z in [q.set_index('m')]])
 fig,aa=panels('Active roster (thousands)')
 for d,ax in zip(D,aa):
    z=np.array([q[1:] for q in clock if q[0]==d]);ax.bar(range(4),z[:,1]/1000,color=C[2],width=.57);ax.set_xticks(range(4),['2022','2023','2024','2025'],fontsize=7)
 save(2)
 fig,aa=panels('Query NDCG at ten')
 for d,ax in zip(D,aa):
    for j,key in enumerate(['CaTH','Graph','Walk3']):
        z=v[(v.d==d)&(v.m==key)];line(ax,range(4),z.N,j,key)
    ax.set_xticks(range(4),['2022','2023','2024','2025'],fontsize=7)
 legend(fig,aa,3);save(3)
 fig,aa=panels('Anchor NDCG at ten')
 for d,ax in zip(D,aa):
    for j,key in enumerate(['CaTH','Graph','Profile','Flat']):
        line(ax,range(3),[sub(d,k).N[key] for k in ['One','Few','Many']],j,key)
    ax.set_xticks(range(3),['1','2 to 4','5+']);ax.set_xlabel('Earlier documents')
 legend(fig,aa,4);save(4)
 fig,aa=plt.subplots(1,2,figsize=(6.4,2.8),sharey=True,layout='constrained')
 for ax,k in zip(aa,['All','One']):
    ax.set_title('All queries' if k=='All' else 'One document',fontsize=9)
    ax.axvline(0,c='gray',lw=.8,ls=':');labels=[]
    for j,d in enumerate(D):
        for h,key in enumerate(['Graph','Flat','Walk3']):
            z=single(b[(b.d==d)&(b.group==k)&(b.against==key)]);l=j*3+h
            ax.plot([z.low,z.high],[l,l],color=C[j],lw=1.4);ax.plot(z.delta,l,['o','s','^'][j],c=C[j]);labels.append(d+' / '+key)
    ax.set(yticks=range(9),yticklabels=labels,ylim=(8.7,-.7),xlabel='CaTH minus reference');ax.tick_params(labelsize=7.4)
 save(5)
 fig,aa=panels('Mean gate weight')
 for ax,d in zip(aa,D):
    z=g[(g.d==d)&(g.f==100)].sort_values('low',ascending=False)
    bot=np.zeros(2)
    for j,key in enumerate(['profile','graph','joint']):
        ax.bar(range(2),z[key],bottom=bot,label=key.title(),color=C[j],width=.54,hatch=['','//','..'][j],edgecolor='white');bot+=z[key].values
    ax.set_xticks([0,1],['One','More']);ax.set_ylim(0,1.02)
 legend(fig,aa,3);save(6)
 fig,aa=panels('NDCG at ten')
 for ax,d in zip(aa,D):
    for j,key in enumerate(['CaTH','Graph','Profile']):
        q=m[(m.d==d)&(m.m==key)].groupby('f').N
        a0=single(p[(p.d==d)&(p.m==key)&(p.f=='100')]).N
        xx=[25,50,100];line(ax,xx,list(q.mean())+[a0],j,key)
        ax.fill_between(xx,list(q.min())+[a0],list(q.max())+[a0],color=C[j],alpha=.14)
    ax.set(xticks=xx,xlabel='Retention (%)')
 legend(fig,aa,3);save(7)
 fig,aa=panels('Queries retained (%)')
 for ax,d in zip(aa,D):
    qq=p[(p.d==d)&(p.m=='CaTH')].set_index('f')
    ax.bar(range(3),[100*qq.queries[k]/qq.queries['100'] for k in ['Active','Hard','Matched']],color=C[:3],width=.6)
    ax.set_xticks(range(3),['Active','Hard','Matched'],fontsize=7.5);ax.set_ylim(0,105)
 save(8)
 fig,aa=panels('NDCG at ten')
 for ax,d in zip(aa,D):
    for j,key in enumerate(['CaTH','Graph','Flat']):
        vals=r[(r.d==d)&(r.m==key)].N.to_numpy()
        ax.scatter(j+.16*np.linspace(-1,1,10),vals,color=C[j],s=14,marker=['o','s','^'][j]);ax.hlines(vals.mean(),j-.29,j+.29,color='black',lw=.9)
    ax.set_xticks(range(3),['CaTH','Graph','Flat'])
 save(9)
 fig,aa=plt.subplots(1,2,figsize=(6.4,2.55),layout='constrained')
 for ax,typ in zip(aa,['aligned','uniform']):
    for j,key in enumerate(['CaTH','Graph','Decay','Random']):
        vals=s[(s.kind==typ)&(s.m==key)].N.to_numpy()
        ax.scatter(j+np.linspace(-.13,.13,len(vals)),vals,color=C[j],s=15,marker=['o','s','^','D'][j]);ax.hlines(vals.mean(),j-.28,j+.28,color='black',lw=1.1)
    ax.set_xticks(range(4),['CaTH','Graph','Decay','Random']);ax.set_title(typ.capitalize(),fontsize=9)
 aa[0].set_ylabel('NDCG at ten');save(10)
 fig,aa=plt.subplots(1,2,figsize=(6.55,2.55),layout='constrained')
 for ax,k,title in zip(aa,['changed','maximum'],['Changed list retained','Largest absolute change']):
    for j,d in enumerate(D):
        z=c[c.d==d];line(ax,z.rho,z[k],j,d)
    ax.set(xlabel='Allowed NDCG change',ylabel=title);ax.grid(axis='y',alpha=.2)
 legend(fig,aa,3);save(11)
 fig,ax=plt.subplots(figsize=(5.8,2.6),layout='constrained')
 for j,d in enumerate(D):
    z=t[t.d==d].groupby('n').ms
    line(ax,z.median().index,z.median(),j,d)
    ax.fill_between(z.median().index,z.quantile(.1),z.quantile(.9),color=C[j],alpha=.14)
 ax.set(xlabel='Precomputed candidate rows',ylabel='Elapsed time (ms)',xscale='log',yscale='log');ax.set_xticks(sorted(t.n.unique()),sorted(t.n.unique()));ax.legend();ax.grid(axis='y',alpha=.2);save(12)
if __name__=='__main__':arch();report()
