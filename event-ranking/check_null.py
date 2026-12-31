"""Check conditional moments, including overlapping pairs of occupied slots."""
from itertools import combinations,product
from math import comb
import numpy as np
def check():
    checks=0
    for m in range(1,4):
        for sizes in product(range(1,5),repeat=m):
            n=sum(sizes); M=sum(comb(a,2) for a in sizes)
            shared=3*sum(comb(a,3) for a in sizes)
            disjoint=comb(M,2)-shared
            label=np.repeat(range(m),sizes)
            for l in range(n+1):
                def p(k):return comb(l,k)/comb(n,k) if n>=k else 0
                mu=M*p(2)
                var=mu+2*shared*p(3)+2*disjoint*p(4)-mu**2
                values=[]
                for ix in combinations(range(n),l):
                    h=np.bincount(label[list(ix)],minlength=m)
                    values.append(int(h@(h-1))//2)
                assert abs(np.mean(values)-mu)<1.e-10 and abs(np.var(values)-var)<1.e-10
                checks+=1
    print('Conditional moments verified on',checks,'size-vector / hit-count combinations')
if __name__=='__main__': check()
