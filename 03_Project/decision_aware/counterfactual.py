"""Reconstruct exactly the retained trunks before and after correction."""
from .deploy import test
from .train import config
from .core import *
def replay(dest,jobs,seeds):
    rows=[]
    for i,weak in jobs:
        if weak or i>=14:continue
        for seed in seeds:
            j=Job(i,seed)
            _,d=j.run('DA',1)
            after=test(j,d,'DA')
            d[:,5]=d[:,4]
            before=test(j,d,'before')
            for key in ['gain_fork','gain_first','regret','acc']:
                after['before_'+key]=before[key]
                after['diff_'+key]=after[key]-before[key]
            rows.append(after)
    save(dest/'counterfactual.csv',rows)
if __name__=='__main__':replay(*config())
