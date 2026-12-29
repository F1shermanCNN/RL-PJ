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
struct Step { int s,a; double z,target; };
// cfg: S,A,H,start,ordinary,seed,method,cap,mode,epochs,K,alias,maxrows
// mode 0 = transition cap, 1 = batch/time trace, 2 = frozen probes
extern "C" __declspec(dllexport) int train(const int* cfg,const int* nxt,const int* fork,
 const double* pay,double* p,double* v,double* counts,const double* truth,const int* high,
 const double* params,double* out){
 const int S=cfg[0],A=cfg[1],H=cfg[2],start=cfg[3],ordinary=cfg[4],seed=cfg[5],method=cfg[6],
 cap=cfg[7],mode=cfg[8],epochs=cfg[9],K=cfg[10],alias=cfg[11],limit=cfg[12];
 const double slip=params[0],timeLimit=params[1],lr=params[2],rate=params[3];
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
        swap(y,next);
    }
    return y[start];
 };
 vector<int> x(H+1),a(H),vis(S);
 vector<double> old(S*A),grad(S*A),wins(S),mc(H+1),z(H),target(H);
 vector<Step> data;
 data.reserve(8*H);
 int cost=0,n=0,base=0,rows=0,hits=0,valid=0,good=0,clipped=0,checks=0;
 double elapsed=0,mse=0,total=0;
 auto record=[&](){
    auto u=out+rows++*13;
    u[0]=cost;u[1]=base;u[2]=n;u[3]=elapsed;u[4]=success();u[5]=hits;u[6]=mse;
    u[7]=valid;u[8]=good;u[9]=total;u[10]=clipped;u[11]=checks;u[12]=rows-1;
 };
 record();
 while(rows<limit){
    data.clear();
    int batch=0;
    bool stop=false;
    auto tic=Clock::now();
    for(;batch<8;batch++){
        x[0]=start;
        int L=0;
        while(L<H && pay[x[L]]<0){
            a[L]=act(x[L],main);x[L+1]=move1(x[L],a[L],main);L++;
        }
        double r=main.u()<pay[x[L]];
        int fee=L;
        auto rollout=[&](int t,bool fixed){
            int s=x[t];
            for(int h=t;h<H && pay[s]<0;h++){
                int u=(fixed && h==t)?a[t]:act(s,aux);
                s=move1(s,u,aux);fee++;
            }
            return double(aux.u()<pay[s]);
        };
        if(method==4){
            mc[L]=0;
            for(int t=0;t<L;t++){
                mc[t]=0;
                for(int k=0;k<K;k++)mc[t]+=rollout(t,false)/K;
            }
        }
        double gae=0;
        for(int t=L-1;t>=0;t--){
            int s=x[t],c=s/alias;
            double nextV=t+1==L?r:v[x[t+1]/alias];
            gae=nextV-v[c]+.95*gae;
            target[t]=(method==2 || method>=5)?gae+v[c]:r;
            z[t]=r-v[c];
            if(method==2 || method>=5)z[t]=gae;
            if(method==4)z[t]=(t+1==L?r:mc[t+1])-mc[t];
            if(H-t<=32 && fork[s] && (method==1 || method==3 || method>=5) && sel.u()<rate){
                if(method==5){
                    // Selective MC replacement with independent V(s), V(s') on eligible edges.
                    double delta=0;
                    for(int k=0;k<K;k++)delta+=((t+1==L?r:rollout(t+1,false))-rollout(t,false))/K;
                    z[t]=delta;
                }else{
                    double q=r;
                    for(int k=0;k<K;k++)q+=rollout(t,true);
                    z[t]=q/(K+1)-v[c];
                }
            }
        }
        if((mode==0 || mode==3 || mode==4) && cost+fee>cap){stop=true;break;}
        cost+=fee;base+=L;n++;
        for(int t=0;t<L;t++){
            int s=x[t],ix=t*S+s;
            if(mode==2 || mode==4){
                double tr=truth[ix*A+a[t]],d=z[t]-tr;
                total+=d*d;
                if(high[ix]){
                    hits++;mse+=d*d;
                    if(abs(tr)>1e-4){valid++;good+=tr*z[t]>0;}
                }
            }
            data.push_back({s,a[t],z[t],target[t]});
        }
    }
    if(!batch)break;
    if(mode!=2 && mode!=4){
        copy(p,p+S*A,old.begin());
        for(int epoch=0;epoch<epochs;epoch++){
            fill(grad.begin(),grad.end(),0.);
            for(auto t:data){
                int j=t.s*A+t.a;
                double ratio=p[j]/old[j];
                if(method>=2){
                    checks++;
                    if((t.z>0 && ratio>1.2)||(t.z<0 && ratio<.8)){clipped++;continue;}
                }
                double w=t.z*ratio;
                grad[j]+=w;
                for(int k=t.s*A;k<(t.s+1)*A;k++)grad[k]-=p[k]*w;
            }
            for(int s=0;s<S;s++){
                double norm=0;
                for(int j=s*A;j<(s+1)*A;j++){p[j]*=exp(lr*grad[j]/batch);norm+=p[j];}
                for(int j=s*A;j<(s+1)*A;j++)p[j]/=norm;
            }
        }
        if(method!=4){
            for(auto t:data){int c=t.s/alias;wins[c]+=t.target;vis[c]++;}
            for(int s=0;s<S;s++)if(vis[s]){
                if(method==2 || method>=5)v[s]+=.2*(wins[s]/vis[s]-v[s]);
                else v[s]=(v[s]*(counts[s]+1)+wins[s])/(counts[s]+vis[s]+1);
                counts[s]+=vis[s];wins[s]=0;vis[s]=0;
            }
        }
    }
    elapsed+=chrono::duration<double,milli>(Clock::now()-tic).count();
    if(mode==4){if(stop || cost>=cap)break;continue;}
    record();
    if(mode==3 && (cost>=cap || out[(rows-1)*13+4]>=params[4]))break;
    if(stop || (mode==0 && cost>=cap) || (mode==1 && rows>(epochs==1?32:8) && elapsed>=timeLimit) || (mode==2 && n>=64))break;
 }
 if(mode==4)record();
 return rows;
}
