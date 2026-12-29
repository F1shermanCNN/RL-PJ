"""Check the contribution of the selector using shared simulations on overlapping picks."""
from .deploy import test
from .train import config
from .core import *
def matched(dest,jobs,seeds):
    result=[]
    for i,weak in jobs:
        if weak or i>=14:continue
        for seed in seeds:
            j=Job(i,seed)
            for m in ('Random','Disagree','DA'):
                r,d=j.run(m,1,keyed=True)
                q=test(j,d,m)
                q['branch']=r[-1,2]
                if m=='Random':ref=d
                size=min(len(d),len(ref))
                same=(ref[:size,7]*d[:size,7])>0
                assert np.array_equal(ref[:size,5][same],d[:size,5][same])
                q['same']=same.sum();q['picks']=d[:,7].sum()
                result.append(q)
    save(dest/'deploy'/'matched.csv',result)
if __name__=='__main__':matched(*config())

