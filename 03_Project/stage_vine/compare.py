"""Extended ablations. Use this entry point for the 23-method Standard run."""
from .followup import experiment,argparse
experiment.methods.update({
'Rise4':('DA',dict(share=.04,schedule=3)),
'RandFade':('Random',dict(share=.04,schedule=1)),
'DiffFade':('Disagree',dict(share=.04,schedule=1)),
'Auto4':('DA',dict(share=.04,schedule=2))})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--standard',action='store_true');p.add_argument('--tag',required=True)
    a=p.parse_args();experiment.run(a.standard,a.tag)
