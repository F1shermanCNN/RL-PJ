"""读取 Quick 任务的真实成本与速度，外推两个正式计划，不运行任何训练。"""
import json
from pathlib import Path
from .run import load,plan

def forecast(root=Path('results_v2/quick')):
    quick=load(root/'summary.csv')
    for level in ('standard','full'):
        cfg=json.loads(Path(__file__).with_name(level+'.json').read_text())
        jobs=list(plan(cfg))
        seconds=0
        for name,seed,warm,m in jobs:
            if m.startswith('E') and 'x' in m and m.split('x')[1]!='1':
                m=m.split('x')[0]+'x1' if m.split('x')[0]!='E2' else m
            if warm: name='maze'
            r=next(a for a in quick if a['map']==name and float(a['warm'])==warm and a['method']==m)
            data=load(root/'runs'/f'{name}_0_{round(warm*100)}_{m}_curve.csv')
            last=data[-1]
            speed=float(last['seconds'])/int(last['updates'])
            price=max(1,int(last['steps'])/int(last['updates']))
            compute=max(cfg['seconds'],speed*cfg['updates'],speed*cfg['steps']/price)
            overhead=max(0,float(r['elapsed'])-float(last['seconds']))
            seconds+=compute+overhead*cfg['reps']/256
        print(level,len(jobs),'jobs, approximately',round(seconds),'seconds excluding plots')
if __name__=='__main__':forecast()

