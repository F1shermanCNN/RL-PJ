"""Generate isolated training engine from the original DA sources, once in a new directory."""
from pathlib import Path
here=Path(__file__).parent
def patch(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
s=(here.parent/'decision_aware/engine.cpp').read_text('utf-8-sig')
s=patch(s,' auto success=', ''' // Training only. Cache exact continuation values for logging, never for control.
 const int W=min(H,cfg[14]);
 vector<double> follow(S*W),expected(S*W);
 const double begin=params[4],end=params[5];
 const int schedule=cfg[16]; // 0 window, 1 linear, 2 empirical feedback
 int fixed=0,harmed=0,valid=0,checkpointOff=0,blocks=0,bad=0;
 double evidence=0,credit=0;
 bool stopped=false;
 auto success=''')
s=patch(s,'        swap(y,next);','''        if(t<W && cfg[17]){
            copy(y.begin(),y.end(),follow.begin()+S*t);
            copy(next.begin(),next.end(),expected.begin()+S*t);
        }
        swap(y,next);''')
s=patch(s,'auto o=out+rows*7;', 'auto o=out+rows*14;')
s=patch(s,'rows++;','''o[7]=selected;o[8]=valid;o[9]=fixed;o[10]=harmed;
    o[11]=stopped;o[12]=checkpointOff;o[13]=blocks;rows++;''')
s=patch(s,'    int batch=0;', '''    const int prior=base+extra;
    const double progress=double(prior)/cap;
    int batch=0;''')
s=patch(s,'    if(method==12)allowance=cap-base;', '''    if(schedule==1 || schedule==3 || begin>0){
        // Pay only for steps inside the active window, no saving up during the idle prefix.
        double factor=schedule==1?max(0.,1-progress/end):(schedule==3?progress:1.);
        if(progress>=begin && progress<end)
            credit+=data.size()*factor*branchCap/(cap-factor*branchCap);
        allowance=min(cap-base,int(credit));
    }
    if(progress<begin || progress>=end || stopped)order.clear();''')
s=patch(s,'        b.z=q/K-v[b.s/alias];b.selected=true;selected++;\n    }','''        b.z=q/K-v[b.s/alias];b.selected=true;selected++;
        // Offline sign audit uses the actual pre-update policy for this batch.
        if(cfg[17]){
            int y0=(H-b.t-1)*S;
            auto u=[&](int a){return follow[y0+nxt[b.s*A+a]];};
            double alt=0;
            if(ordinary)alt=.5*(u((b.a+A-1)%A)+u((b.a+1)%A));
            else for(int a=0;a<A;a++)alt+=u(a)/A;
            double truthA=(1-slip)*u(b.a)+slip*alt-expected[y0+b.s];
            if(abs(truthA)>1e-4){
                valid++;
                fixed+=(b.g*truthA<0 && b.z*truthA>0);
                harmed+=(b.g*truthA>0 && b.z*truthA<0);
            }
        }
        if(schedule==2){
            // Hold each of four new returns out in turn. Their sum is q minus original.
            // Proxy for change of sign quality, weighted by held-out excess return.
            double val=v[b.s/alias],ones=q-b.r;
            auto sign=[](double x){return (x>0)-(x<0);};
            for(int r=0;r<2;r++)
                evidence+=(r?ones:k-ones)*(sign((q-r)/k-val)-sign(b.g))*(r-val)/k;
            if(selected%64==0){
                blocks++;bad=evidence<=0?bad+1:0;evidence=0;
                if(bad>=2){ stopped=true;checkpointOff=base+extra;break; }
            }
        }
    }''')
with (here/'engine.cpp').open('x') as f:f.write(s)
s=(here.parent/'decision_aware/core.py').read_text('utf-8-sig')
s=patch(s,'keyed=False):','''keyed=False,begin=0.,end=1.,schedule=0,audit=True):
        assert mode==0 and method in ('GAE','Random','Disagree','DA') and not fresh and K==5
        assert 0<=begin<end<=1 and schedule in (0,1,2,3)''')
s=patch(s,'int(keyed)]','int(keyed),schedule,int(audit)]')
s=patch(s,'15000,7','15000,14')
s=patch(s,'share,self.threshold]','share,self.threshold,begin,end]')
with (here/'core.py').open('x') as f:f.write(s)

