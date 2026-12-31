#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
using namespace std;
// Candidate vectors supplied in anchor-major order. Disjoint queries, identical tie keys.
extern "C" void evaluate(int queries,int *ends,int *idx,float* s,double* tie,
 unsigned char *y, int *id,int *ranks,int *top,double *stats) {
 for(int a=0;a<queries;++a){
  int l=ends[a],h=ends[a+1];
  vector<int> v(idx+l,idx+h);
  sort(v.begin(),v.end(),[&](int i,int j){return s[i]==s[j]?tie[i]<tie[j]:s[i]>s[j];});
  int count=0;double* r=stats+6*a;
  for(int z=0;z<h-l;++z){
    int q=v[z]; if(z<10)top[a*10+z]=id[q];
    if(y[q]){
       ranks[q]=z+1;
       if(count==0)r[1]=1./(1+z);
       r[2]+=(z<5);r[3]+=(z<10);r[4]+=(z<20);
       if(z<10)r[0]+=1./log2(2.+z);
       if(count++<10)r[5]+=1./log2(1.+count);
    }
  }
  if(count){r[0]/=r[5];for(int t=2;t<5;t++)r[t]/=count;}
 }
}
