"""Store synthetic streams and compact rank-candidate maps for local audit."""
from build import *
from pathlib import Path
import csv
out=Path('derived');out.mkdir(exist_ok=True)
for m in ['block','closure','uniform']:
    for seed in range(100,105):
        t,e,n=synthetic(m,seed)
        with (out/f'{m}-{seed}.csv').open('w') as f:
            c=csv.writer(f);c.writerow(['time','members'])
            for a,b in zip(t,e):c.writerow([a,' '.join(map(str,b))])
for d in real:
    for k in range(7,10):
        with np.load(f'cache/{d}_{k}.npz') as z:
            i,j,y,n=z['i'],z['j'],z['y'],int(z['n'])
            mask=np.zeros((n,n),dtype='uint8');mask[i,j]=1;mask[i[y],j[y]]=2
            np.savez_compressed(out/f'{d}-{k}.npz',status=mask,metadata=z['meta'])
