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
double sq(double x){return x*x;}
// mode 0 frozen, 1 learning, 2 matched local probes. rule 0 RF,1 GAE,2 structural,3 random.
extern "C" __declspec(dllexport) void run(int S,int A,int H,int start,int ordinary,int seed,int cap,
 int mode,int rule,int M,int K,double P,double slip,const int* nxt,const int* flags,const double* pay,
 double* p,double* v,const double* prob,double* counts,const double* adv,const double* val,
 const int* high,const double* g,double* out){
    RNG main{uint64_t(seed)*1000000007ULL},sel{uint64_t(seed)*1500000001ULL},aux{uint64_t(seed)*1900000043ULL};
    auto action=[&](int s,RNG& rng){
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
    vector<int> x(H+1),a(H),hist(S),used;
    vector<double> G(S*A),wins(S),z(H),part(H*A);
    int n=0,batch=0,cost=0,base=0,updates=0,vis=0,hit=0,covered=0,valid=0,good=0,branches=0,forks=0;
    double mse=0,all=0,local=0,vm=0,fm=0;
    while(cost<cap){
        int L=0;
        x[0]=start;
        while(L<H && pay[x[L]]<0){
            a[L]=action(x[L],main);
            x[L+1]=move1(x[L],a[L],main);L++;
        }
        double r=main.u()<pay[x[L]];
        int fee=L,nb=0,nh=0;
        for(int t=L-1;t>=0;t--){
            int s=x[t],ix=t*S+s;
            if(mode==2 && !high[ix])continue;
            auto d=&part[t*A];
            fill(d,d+A,0.);
            bool branch=mode==2 || (H-t<=32 && ((rule==2 && (flags[s]&1) && sel.u()<P) || (rule==3 && sel.u()<prob[t]*P)));
            if(!branch){
                z[t]=rule==1?((t+1==L?r:v[x[t+1]]+.95*z[t+1])-v[s]):r-v[s];
                d[a[t]]=z[t];
            }else{
                nb++; if(high[ix])nh++;
                double mean=0;
                for(int j=0;j<M;j++){
                    int act=j?action(s,aux):a[t];
                    double q=j?0:r;
                    for(int k=(j==0);k<K;k++){
                        int y=s;
                        for(int h=t;h<H && pay[y]<0;h++){
                            y=move1(y,h==t?act:action(y,aux),aux);fee++;
                        }
                        q+=aux.u()<pay[y];
                    }
                    q/=K;
                    if(!j)z[t]=q-v[s];
                    mean+=q/M;
                    d[act]+=(q-v[s])/M;
                }
                if(mode==2)vm+=sq(mean-val[ix]);
            }
            double total=0;
            for(int j=0;j<A;j++)total+=d[j];
            for(int j=0;j<A;j++)d[j]-=total*p[s*A+j];
        }
        if(mode!=2 && cost+fee>cap)break;
        cost+=mode==2?L:fee;base+=L;n++;batch++;branches+=nb;covered+=nh;
        for(int t=0;t<L;t++){
            int s=x[t],ix=t*S+s;
            if(mode==2 && !high[ix])continue;
            double truth=adv[ix*A+a[t]],err=sq(z[t]-truth);
            all+=err;
            if(flags[s]&2){fm+=err;forks++;}
            if(high[ix]){
                vis++;mse+=err;
                if(abs(truth)>1e-4){valid++;good+=truth*z[t]>0;}
                if(H-t<=32 && (flags[s]&1))hit++;
                for(int j=0;j<A;j++)local+=sq(part[t*A+j]-p[s*A+j]*adv[ix*A+j]);
            }
            if(mode==1){
                if(!hist[s]++)used.push_back(s);
                wins[s]+=r;
            }
            for(int j=0;j<A;j++)G[s*A+j]+=part[t*A+j];
        }
        if(mode==1 && batch==8){
            for(int s:used){
                double norm=0;
                for(int j=s*A;j<(s+1)*A;j++){p[j]*=exp(.3*G[j]/batch);norm+=p[j];G[j]=0;}
                for(int j=s*A;j<(s+1)*A;j++)p[j]/=norm;
                v[s]=(v[s]*(counts[s]+1)+wins[s])/(counts[s]+hist[s]+1);
                counts[s]+=hist[s];wins[s]=0;hist[s]=0;
            }
            used.clear();updates++;batch=0;
        }
        if(mode==2 && vis>=512)break;
    }
    if(mode==1 && batch){
        for(int s:used){
            double norm=0;
            for(int j=s*A;j<(s+1)*A;j++){p[j]*=exp(.3*G[j]/batch);norm+=p[j];}
            for(int j=s*A;j<(s+1)*A;j++)p[j]/=norm;
        }
        updates++;
    }
    double ge=0;
    if(!mode)for(int j=0;j<S*A;j++)ge+=sq(G[j]/n-g[j]);
    out[14]=double(covered)/vis;out[0]=cost;out[1]=n;out[2]=base;out[3]=branches;out[4]=updates;out[5]=vis;
    out[6]=mse/vis;out[7]=double(good)/valid;out[8]=local/vis;out[9]=ge;out[10]=vm/vis;
    out[11]=all/base;out[12]=forks?fm/forks:-1;out[13]=double(hit)/vis;
}


