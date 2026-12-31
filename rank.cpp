#include <algorithm>
#include <numeric>
#include <vector>
using namespace std;
extern "C" void measure(int n,int *ends,float *s,double *tie,unsigned char *y,int *id,int *rank,int *top){
 for(int k=0;k<n;k++){
  int a=ends[k],b=ends[k+1],m=min(10,b-a);
  auto better=[&](int i,int j){return s[i]==s[j]?tie[i]<tie[j]:s[i]>s[j];};
  vector<int> v(b-a); iota(v.begin(),v.end(),a);
  partial_sort(v.begin(),v.begin()+m,v.end(),better);
  for(int t=0;t<m;t++)top[k*10+t]=id[v[t]];
  for(int j=a;j<b;j++)if(y[j]){
   int r=1;
   for(int i=a;i<b;i++)r+=better(i,j);
   rank[j]=r;
  }
 }
}
