// Finite-horizon three-route GridWorld. Each call trains a fresh tabular policy.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using namespace std;
struct RNG{
 uint64_t z;
 double u(){
   uint64_t x=(z+=0x9e3779b97f4a7c15ULL);
   x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
   x=(x^(x>>27))*0x94d049bb133111ebULL;
   return ((x^(x>>31))>>11)*0x1p-53;
 }
};
struct Path{int x[128],a[128],len,hit,win,at;};
// kind 0 RF, 1 GAE, 2 fixed vine, 3 redraw vine, 4 fixed vine with all edges reused
extern "C" __declspec(dllexport) void train(int S,int H,int hub,int seed,int cap,int kind,int stop,
 double beta,double slip,const int* next,const int* goal,const double* odds,double* logits,double* out){
 RNG trunk{uint64_t(seed)*1000000007ULL},extra{uint64_t(seed)*1900000043ULL};
 vector<double> p(S*4),v(S,.5),grad(S*4),wins(S);
 vector<int> seen(S),counts(S),visit(S);
 double f[3]={1./3,1./3,1./3},freq[3]={},first[3]={},mainFirst[3]={};
 int cost=0,n=0,bill=0,num=0,up=0,batch=0,covered=0,covmain=0,baseCost=0;
 auto policy=[&](int s){
   double sum=0;
   for(int j=s*4;j<s*4+4;j++){p[j]=next[j]<0?0:exp(logits[j]);sum+=p[j];}
   for(int j=s*4;j<s*4+4;j++)p[j]/=sum;
 };
 for(int s=0;s<S;s++)policy(s);
 auto sample=[&](Path& path,int start,int limit,int firstAction,RNG& rng){
   int s=start,t=0;path.at=-1;
   while(t<limit && goal[s]<0){
      if(s==hub && path.at<0)path.at=t;
      int a=firstAction;
      if(t>0||a<0){
          double u=rng.u();
          for(int j=0;j<4;j++)if(next[4*s+j]>=0){a=j;if((u-=p[4*s+j])<0)break;}
      }
      path.x[t]=s;path.a[t++]=a;
      double w=rng.u();
      if(w<slip){
          int b=next[s*4+int(4*w/slip)]; if(b>=0)s=b;
      }else s=next[4*s+a];
   }
   path.len=t;path.hit=goal[s];path.win=path.hit>=0 && rng.u()<odds[path.hit];
 };
 auto score=[&](Path& path){
    return path.win?1.+beta*(1./3-f[path.hit]):0.;
 };
 auto add=[&](int s,int a,double z){
   grad[s*4+a]+=z;
   for(int j=0;j<4;j++)grad[s*4+j]-=p[s*4+j]*z;
 };
 auto update=[&](){
   if(!batch)return;
   for(int s=0;s<S;s++)if(visit[s]){
      for(int j=s*4;j<s*4+4;j++){logits[j]+=.3*grad[j]/batch;grad[j]=0;}
      policy(s);
      v[s]+= (wins[s]-visit[s]*v[s])/(min(100,counts[s])+visit[s]+2.);
      counts[s]+=visit[s];wins[s]=0;visit[s]=0;
   }
   double tot=freq[0]+freq[1]+freq[2];
   if(tot>0)for(int j=0;j<3;j++){f[j]=.9*f[j]+.1*freq[j]/tot;freq[j]=0;}
   up++;batch=0;
 };
 Path paths[5];
 while(cost<cap && n<stop){
   Path &a=paths[0];sample(a,0,H,-1,trunk);
   int m=(kind>=2 && a.at>=0)?5:1;
   int fee=a.len;
   for(int j=1;j<m;j++){
      sample(paths[j],hub,H-a.at,kind==3?-1:a.a[a.at],extra);
      fee+=paths[j].len;
   }
   if(cost+fee>cap)break;
   cost+=fee;n++;baseCost+=a.len;batch++;
   double avg=0;
   for(int j=0;j<m;j++){
      auto &path=paths[j];
      avg+=score(path)/m;
      if(path.win){
          int h=path.hit;
          if(!first[h])first[h]=cost;
          if(!j && !mainFirst[h])mainFirst[h]=cost;
          freq[h]+=1./m;
      }
      for(int t=0;t<path.len;t++){
          int s=path.x[t];
          if(!seen[s])covered++;
          if(!j && seen[s]!=2)covmain++;
          seen[s]=j?max(1,seen[s]):2;
      }
   }
   if(cost<=12000){bill=covered;num=covmain;}
   double gae=0,r=score(a);
   for(int t=a.len-1;t>=0;t--){
      int s=a.x[t];double z=r-v[s];
      if(kind==1){gae=(t==a.len-1?r:v[a.x[t+1]])-v[s]+.95*gae;z=gae;}
      if(kind==2 && t==a.at)z=avg-v[s];
      if(kind>=3 && m>1)z=(t<a.at?avg-v[s]:z/m);
      add(s,a.a[t],z);
      visit[s]++;wins[s]+=r;
   }
   if(kind>=3)for(int j=1;j<m;j++){
       auto &path=paths[j];double u=score(path);
       for(int t=0;t<path.len;t++)add(path.x[t],path.a[t],(u-v[path.x[t]])/m);
   }
   if(batch==8)update();
 }
 update();
 out[0]=cost;out[1]=n;out[2]=cost-baseCost;out[3]=up;out[4]=covered;out[5]=covmain;
 out[6]=bill;out[7]=num;
 for(int j=0;j<3;j++){out[8+j]=first[j];out[11+j]=mainFirst[j];}
}

