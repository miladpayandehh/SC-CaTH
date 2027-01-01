import numpy as np,pandas as pd
from professional import events,risk
from blocks import blocks
from rank7 import metrics
from protocol import SITES,years
import sys
def run(d):
    for t in years(d)[2]:
        sch=np.load(f'cache/{d}{t}sch.npz')['scores']
        from rank7 import load
        r=load(d,t,100)
        out=metrics(d,t,100,r,{'SCH'+str(k):s for k,s in enumerate(sch)})
        out.to_csv(f'cache/{d}{t}sch.csv',index=False)
if __name__=='__main__':
    for d in sys.argv[1:]:run(d)
