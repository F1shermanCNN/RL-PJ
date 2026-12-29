#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
using namespace std;
// Independent streams for trunks, selection and suffixes (SplitMix64).
struct RNG {
    uint64_t z;
    double u(){
        uint64_t x=(z+=0x9e3779b97f4a7c15ULL);
        x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
        x=(x^(x>>27))*0x94d049bb133111ebULL;
        return ((x^(x>>31))>>11)*0x1p-53;
    }
};
#include <chrono>
using Clock=chrono::steady_clock;
struct Step {int s,a,t; double r,g,z,margin,spread,unc,ent,impact,tie,score; bool eligible,selected;};
// Only the offline error-label oracle reads truth. Baseline history is separate from training.
extern "C" __declspec(dllexport) int sample(const int* cfg,const int* nxt,const int* fork,
 const double* pay,double* p,double* v,double* counts,double* ac,double* aw,const double* truth,
 const double* params,double* out,double* probe,double* snapshots){
 const int S=cfg[0],A=cfg[1],H=cfg[2],start=cfg[3],ordinary=cfg[4],seed=cfg[5],method=cfg[6],
 cap=cfg[7],mode=cfg[8],K=cfg[9],fresh=cfg[10],alias=cfg[11],limit=cfg[12],hist=cfg[13];
 const double slip=params[0],lr=params[1],share=params[2];
 RNG main{uint64_t(seed)*1000000007ULL},sel{uint64_t(seed)*1500000001ULL},aux{uint64_t(seed)*1900000043ULL};
 auto act=[&](int s,RNG& rng){
    double u=rng.u();
    for(int j=0;j<A-1;j++)if((u-=p[s*A+j])<0)return j;
    return A-1;
 };
 auto move1=[&](int s,int a,RNG& rng){
    double u=rng.u();
    if(ordinary)a=(a+(u<slip*.5)-(u>=1-slip*.5)+A)%A;
    else if(u<slip)a=int(A*u/slip);
    return nxt[s*A+a];
 };
 vector<double> y(S),next(S),trans(S*A);
 // Training only. Cache exact continuation values for logging, never for control.
 const int W=min(H,cfg[14]);
 vector<double> follow(S*W),expected(S*W);
 const double begin=params[4],end=params[5];
 const int schedule=cfg[16]; // 0 window, 1 linear, 2 empirical feedback
 int fixed=0,harmed=0,valid=0,checkpointOff=0,blocks=0,bad=0;
 double evidence=0,credit=0;
 bool stopped=false;
 auto success=[&](){
    for(int s=0;s<S;s++)for(int a=0;a<A;a++){
        int j=s*A+a;
        trans[j]=(1-slip)*p[j]+slip*(ordinary?.5*(p[s*A+(a+1)%A]+p[s*A+(a+A-1)%A]):1./A);
    }
    fill(y.begin(),y.end(),0.);
    for(int t=0;t<H;t++){
        for(int s=0;s<S;s++)if(pay[s]>=0)y[s]=pay[s];
        for(int s=0;s<S;s++){
            double q=0;
            for(int j=s*A;j<(s+1)*A;j++)q+=trans[j]*y[nxt[j]];
            next[s]=q;
        }
        if(t<W && cfg[17]){
            copy(y.begin(),y.end(),follow.begin()+S*t);
            copy(next.begin(),next.end(),expected.begin()+S*t);
        }
        swap(y,next);
    }
    return y[start];
 };
 vector<int> x(H+1),a(H),vis(S),order;
 vector<double> grad(S*A),wins(S);
 vector<Step> data;
 data.reserve(8*H);
 int base=0,extra=0,n=0,rows=0,selected=0;
 double ms=0;
 auto record=[&](){
    auto o=out+rows*14;
    o[0]=hist+base+extra;o[1]=base;o[2]=extra;o[3]=n;o[4]=rows;o[5]=ms;
    o[6]=mode==0?success():selected;o[7]=selected;o[8]=valid;o[9]=fixed;o[10]=harmed;
    o[11]=stopped;o[12]=checkpointOff;o[13]=blocks;rows++;
 };
 record();
 int checkpoint=0;
 auto stash=[&](){
    auto dst=snapshots+checkpoint++*(3*A+2)*S;
    copy(p,p+S*A,dst);copy(v,v+S,dst+S*A);copy(counts,counts+S,dst+S*A+S);
    copy(ac,ac+S*A,dst+S*(A+2));copy(aw,aw+S*A,dst+S*(2*A+2));
 };
 int branchCap=int((cap+hist)*share+.0001);
 while(rows<limit && base+extra<cap){
    data.clear();order.clear();
    const int prior=base+extra;
    const double progress=double(prior)/cap;
    int batch=0;
    auto tic=Clock::now();
    for(;batch<8;batch++){
        x[0]=start;
        int L=0;
        while(L<H && pay[x[L]]<0){
            a[L]=act(x[L],main);x[L+1]=move1(x[L],a[L],main);L++;
        }
        double r=main.u()<pay[x[L]];
        if(L+base+extra>cap)break;
        n++;base+=L;
        double gae=0,fast=0,mid=0,full=0;
        int first=data.size();data.resize(first+L);
        for(int t=L-1;t>=0;t--){
            int s=x[t],c=s/alias;
            double delta=(t+1==L?r:v[x[t+1]/alias])-v[c];
            gae=delta+.95*gae;fast=delta+.5*fast;mid=delta+.8*mid;full=delta+full;
            double mean=(gae+fast+mid+full)*.25;
            double sd=sqrt(max(0.,(gae*gae+fast*fast+mid*mid+full*full)*.25-mean*mean));
            double low=1,hi=0,ent=0;
            bool ok=fork[s] && H-t<=cfg[14];
            if(ok)for(int j=s*A;j<(s+1)*A;j++){
                double q=(aw[j]+4*v[c])/(ac[j]+4);
                low=min(low,q);hi=max(hi,q);
                ent-=p[j]*log(max(1.e-100,p[j]));
            }
            double unc=sqrt((v[c]*(1-v[c])+.01)/(counts[c]+1));
            double u=sel.u();
            Step b={s,a[t],t,r,gae,gae,-abs(gae),sd,unc,ent,hi-low,u,0,ok,false};
            switch(method){
              case 1:b.score=u;break;
              case 2:b.score=b.margin;break;
              case 3:b.score=sd;break;
              case 4:b.score=unc;break;
              case 5:b.score=ent;break;
              case 6:b.score=b.impact;break;
              case 7:b.score=sd*b.impact;break;
              case 8:b.score=unc*b.impact;break;
              case 9:b.score=(truth[(t*S+s)*A+a[t]]*gae<0);break;
              case 10:b.score=u;break;
              case 11:b.score=1./(.01+abs(gae))*b.impact;break;
              case 12:b.score=1;break;
            }
            data[first+t]=b;
            if(ok && method && method!=13 && (method!=10 || u<.125))order.push_back(first+t);
        }
    }
    if(!batch)break;
    // Causal gate: replay in chronological order, using only past credit, current state and history.
    if(method==13){
        int used=base-int(data.size());
        for(int i=0;i<(int)data.size();i++){
            auto &b=data[i];
            if(b.eligible && b.unc*b.impact>=params[3] && extra+(K-1+fresh)*(H-b.t)<=min(cap-base,int(double(used)*branchCap/(cap-branchCap)))){
                int k=K-1+fresh;
                double q=fresh?0:b.r;
                for(int l=0;l<k;l++){
                    int s=b.s;
                    for(int h=b.t;h<H && pay[s]<0;h++){s=move1(s,h==b.t?b.a:act(s,aux),aux);extra++;}
                    q+=aux.u()<pay[s];
                }
                b.z=q/K-v[b.s/alias];b.selected=true;selected++;
            }
            used++;
        }
    }
    // Accrue an allowance per main step. Scores never divide by cost.
    int allowance=method>=10 && method!=11 ? cap-base :
        min(cap-base,int(double(base)*branchCap/(cap-branchCap)));
    if(schedule==4 || schedule==1 || schedule==3 || begin>0){
        // Pay only for steps inside the active window, no saving up during the idle prefix.
        double factor=schedule==1?max(0.,1-progress/end):(schedule==3?progress:1.);
        if(schedule==4)factor=1+params[6]*(1-2*progress);
        if(progress>=begin && progress<end)
            credit+=data.size()*factor*branchCap/(cap-factor*branchCap);
        allowance=min(cap-base,int(credit));
    }
    if(progress<begin || progress>=end || stopped)order.clear();
    sort(order.begin(),order.end(),[&](int i,int j){
        auto &x=data[i],&y=data[j];return x.score==y.score?x.tie>y.tie:x.score>y.score;
    });
    for(int i:order){
        auto &b=data[i];
        // Optional matched suffix randomness by absolute main-path step, independent of rank order.
        RNG keyed{uint64_t(seed)*1900000043ULL+uint64_t(base-data.size()+i+1)*0x9e3779b97f4a7c15ULL};
        RNG& branchRng=cfg[15]?keyed:aux;
        int k=K-1+fresh;
        if(extra+k*(H-b.t)>allowance)break; // no peeking at suffix outcomes or costs
        double q=fresh?0:b.r;
        for(int l=0;l<k;l++){
            int s=b.s;
            for(int h=b.t;h<H && pay[s]<0;h++){
                s=move1(s,h==b.t?b.a:act(s,branchRng),branchRng);extra++;
            }
            q+=branchRng.u()<pay[s];
        }
        b.z=q/K-v[b.s/alias];b.selected=true;selected++;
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
    }
    if(mode==1){
        int pos=base-int(data.size());
        for(auto b:data){
            double *a=probe+16*pos++;
            a[0]=b.s;a[1]=b.a;a[2]=b.t;a[3]=b.r;a[4]=b.g;a[5]=b.z;
            a[6]=b.eligible;a[7]=b.selected;a[8]=b.margin;a[9]=b.spread;
            a[10]=b.unc;a[11]=b.ent;a[12]=b.impact;a[13]=b.spread*b.impact;
            a[14]=rows;a[15]=b.tie;
        }
    }else{
        fill(grad.begin(),grad.end(),0.);
        for(auto b:data){
            grad[b.s*A+b.a]+=b.z;
            for(int j=b.s*A;j<(b.s+1)*A;j++)grad[j]-=p[j]*b.z;
            int c=b.s/alias;
            wins[c]+=b.g+v[c];vis[c]++;
            ac[b.s*A+b.a]++;aw[b.s*A+b.a]+=b.r;
        }
        for(int s=0;s<S;s++){
            double norm=0;
            for(int j=s*A;j<(s+1)*A;j++){p[j]*=exp(lr*grad[j]/batch);norm+=p[j];}
            for(int j=s*A;j<(s+1)*A;j++)p[j]/=norm;
            if(vis[s]){
                v[s]+=.2*(wins[s]/vis[s]-v[s]);
                counts[s]+=vis[s];wins[s]=0;vis[s]=0;
            }
        }
    }
    ms+=chrono::duration<double,milli>(Clock::now()-tic).count();
    record();
    if(!mode)while(checkpoint<2 && (base+extra)>=cap*(checkpoint?.65:.30))stash();
    if(batch<8)break;
 }
 if(!mode)while(checkpoint<3)stash();
 return rows;
}



