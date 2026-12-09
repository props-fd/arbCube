// Reverse breadth-first search for all 20 triples of target cubies.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
using Triple=std::array<int,3>;
static int turns[6][18][24];
static std::array<Triple,20> groups;
static std::array<std::array<uint8_t,13824>,20> tables;
static int index3(const int *s, const Triple& t) {return (s[t[0]]*24+s[t[1]])*24+s[t[2]];}
static void turn(const int* s,int m,int* out){for(int p=0;p<6;++p) out[p]=turns[p][m][s[p]];}
static void values(const int* s,uint8_t* out){for(int j=0;j<20;++j)out[j]=tables[j][index3(s,groups[j])];}
extern "C" void init(const int* transition,const int* goal){
 for(int p=0;p<6;++p)for(int m=0;m<18;++m)for(int i=0;i<24;++i)turns[p][m][i]=transition[(18*p+m)*24+i];
 int j=0;
 for(int a=0;a<6;++a)for(int b=a+1;b<6;++b)for(int c=b+1;c<6;++c,++j){
  auto& g=groups[j];g={a,b,c};auto& db=tables[j];db.fill(255);int root=index3(goal,g);db[root]=0;
  std::vector<int> queue{root};
  for(size_t i=0;i<queue.size();++i){
   int idx=queue[i];int da=idx/576,dbb=idx/24%24,dc=idx%24;
   for(int m=0;m<18;++m){int nxt=(turns[a][m][da]*24+turns[b][m][dbb])*24+turns[c][m][dc];
    if(db[nxt]==255){db[nxt]=db[idx]+1;queue.push_back(nxt);}
   }
  }
 }
}
extern "C" void observe(const int* states,int count,uint8_t* rows){
 for(int s=0;s<count;++s)for(int m=0;m<18;++m){
  int child[6],grand[6];turn(states+s*6,m,child);for(int k=0;k<6;++k)*rows++=child[k];
  uint8_t dist[16][20];values(child,dist[0]);
  int h[16]={},sum[16]={},ord[15]={};
  for(int d=1;d<16;++d){
   int face=(m/3+1+(d-1)/3)%6;int second=3*face+(d-1)%3;turn(child,second,grand);values(grand,dist[d]);
  }
  for(int d=0;d<16;++d){for(int j=0;j<20;++j){h[d]=std::max(h[d],int(dist[d][j]));sum[d]+=dist[d][j];}if(d)ord[d-1]=d;}
  std::stable_sort(ord,ord+15,[&](int a,int b){return (80*h[a]+sum[a])<(80*h[b]+sum[b]);});
  // Preserve every continuation's aggregate pair of classical bounds for all rankers.
  for(int d=0;d<16;++d){*rows++=h[d];*rows++=sum[d];}
  for(int j=0;j<20;++j){
   int down=0,same=0, best_down=255, consistent=0;
   for(int d=1;d<16;++d){
    down+=dist[d][j]<dist[0][j];same+=dist[d][j]==dist[0][j];
    if(dist[d][j]<dist[0][j]){
     best_down=std::min(best_down,10*h[d]+sum[d]/10);
     consistent+=h[d]==h[ord[0]];
    }
   }
   *rows++=dist[0][j];*rows++=down;*rows++=same;*rows++=consistent;
   *rows++=std::min(best_down,100);*rows++=dist[ord[0]][j];*rows++=dist[ord[1]][j];*rows++=dist[ord[2]][j];
  }
 }
}
// Three ternary deltas per byte describe which second turns help, preserve or hurt a triple.
extern "C" void mask(const int* states,int n,uint8_t* rows){
 for(int i=0;i<n;++i)for(int m=0;m<18;++m){
  int child[6],grand[6];uint8_t d[16][20];
  turn(states+i*6,m,child);values(child,d[0]);
  for(int o=0;o<5;++o)for(int a=0;a<3;++a){
    int s=3*((m/3+o+1)%6)+a;
    turn(child,s,grand);values(grand,d[1+3*o+a]);
  }
  for(int j=0;j<20;++j)for(int o=0;o<5;++o){
   int packed=0;
   for(int a=2;a>=0;--a)packed=3*packed+(1+int(d[1+3*o+a][j])-int(d[0][j]));
   *rows++=packed;
  }
 }
}
