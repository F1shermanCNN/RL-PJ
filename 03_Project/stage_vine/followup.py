"""Exploratory follow-up using the same seeds after noticing Low4 in Quick."""
from . import run as experiment
import argparse
experiment.methods.update({
'Low1':('DA',dict(share=.01)),'Low2':('DA',dict(share=.02)),'Low8':('DA',dict(share=.08)),
'Low4Early':('DA',dict(share=.04,end=.3)),
'Low4Rand':('Random',dict(share=.04)),
'Low4Diff':('Disagree',dict(share=.04)),
'Low4Fade':('DA',dict(share=.04,end=1.,schedule=1))})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--standard',action='store_true');p.add_argument('--tag',required=True)
    a=p.parse_args();experiment.run(a.standard,a.tag)
