from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd
import numpy as np
mpl.rcParams.update({'font.family':'Liberation Sans','font.size':8.5,'ps.fonttype':42,'axes.unicode_minus':False})
navy='#183550'
teal='#00695e'
rust='#a24315'
def save(fig,i):
    p=Path(f'article/Fig{i}.eps')
    fig.savefig(p,format='eps')
    p.write_bytes(p.read_bytes().replace(b'/LiberationSans',f'/SCNEW{chr(i+64)}+LiberationSans'.encode()))
    plt.close(fig)
def diagram():
    fig=plt.figure(figsize=(119/25.4,147/25.4))
    ax=fig.add_axes([0,0,1,1],xlim=(0,100),ylim=(0,100))
    ax.axis('off')
    def panel(x,y,w,h,title,lines,c=navy):
        ax.add_patch(Rectangle((x,y),w,h,facecolor='#f4f7fa',edgecolor=c,lw=.8))
        ax.add_patch(Rectangle((x,y+h-4.4),w,4.4,facecolor=c))
        ax.text(x+2,y+h-2.2,title,color='white',weight='bold',va='center')
        for k,line in enumerate(lines):ax.text(x+2,y+h-7.5-k*3.4,line,color=navy,va='center')
    def arrow(x,y):
        ax.annotate('',(x,y-4),(x,y),arrowprops=dict(arrowstyle='-|>',shrinkA=0,shrinkB=0,color=navy))
    panel(1,86,98,13,'01   Calendar boundary   /   earlier records only',['Keep active endpoints. Remove self and prior partners.','Hold roster, activity and title profiles fixed across graph masks.'])
    for x in [25,75]:arrow(x,86)
    panel(1,64,47,18,'02   Pair evidence   /   24',['8 activity + 3 title features','4 endpoint + 5 path features','2 byline counts + 2 transfers'],teal)
    panel(52,64,47,18,'03   Exposure   /   4',['2 directional fractions of','matches on one document','2 mass per document ratios'],teal)
    for x in [25,75]:arrow(x,64)
    panel(1,43,98,17,'04   Within the entire eligible roster   /   12',['Decay, Walk3, two transfers and two concordance fractions','6 inverse square roots of midranks with zero kept at zero','6 maxima shared by all candidates for the same anchor'])
    for x in [25,75]:arrow(x,43)
    panel(1,21,47,18,'05   Training rows',['Full and quarter histories','All positives + uniform draw','Optional cue leaders'],rust)
    panel(52,21,47,18,'06   Development lists',['Complete graph and roster','Choose sampling and size','by mean NDCG at ten'],rust)
    for x in [25,75]:arrow(x,21)
    panel(1,1,98,16,'07   Frozen predictor   /   40 inputs',['Score every eligible pair with the selected boosted trees.','Sort scores using common random keys for ties.','Only evaluation reads outcomes from the target year.'],navy)
    save(fig,2)
def contrast():
    a=pd.read_csv('tables/contrasts.csv')
    fig,ax=plt.subplots(figsize=(119/25.4,2.4))
    fig.subplots_adjust(left=.18,bottom=.22,right=.96,top=.82)
    ax.axvline(0,color='0.5',lw=.8)
    for i,(m,c,marker) in enumerate([('Walk3',teal,'o'),('Base',rust,'s')]):
        b=a[a.ref==m]
        ax.errorbar(b.delta,np.arange(len(b))+.23*i,xerr=[b.delta-b.lo,b.hi-b.delta],fmt=marker,color=c,capsize=2,ms=4,label='Select minus '+m)
    ax.set_yticks(np.arange(len(b))+.115,b.d)
    ax.invert_yaxis()
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2,frameon=False)
    ax.set_xlabel('Difference in mean NDCG at ten')
    ax.spines[['top','right']].set_visible(False)
    save(fig,4)
if __name__=='__main__':
    for i in range(13,1,-1):Path(f'article/Fig{i}.eps').rename(f'article/Fig{i+1+(i>2)}.eps')
    diagram()
    contrast()
