#include <vector>
#include <cstdint>
#include <array>
#include <unordered_map>
#include <algorithm>
#include <numeric>
typedef uint64_t Key;
struct Project {
 std::vector<int> part;
 std::unordered_map<Key,int> index;
 std::vector<std::array<int,6>> move;
 std::vector<int> slot;
 Project(){}
 Project(const int* indices, int size, const int* T, const int *start) {
    slot.assign(indices,indices+size);
    auto encode=[&](const std::vector<int>& v){int k=0;for(auto a:v)k=k*24+a;return k;};
    std::vector<std::vector<int>> queue(1); for(int p:slot)queue[0].push_back(start[p]);
    index[encode(queue[0])]=0;
    for(size_t i=0;i<queue.size();i++){std::array<int,6> row;
       for(int m=0;m<6;m++){std::vector<int> v;for(size_t j=0;j<slot.size();j++)v.push_back(T[(slot[j]*6+m)*24+queue[i][j]]);
          auto [it,added]=index.emplace(encode(v),queue.size()); if(added)queue.push_back(v);row[m]=it->second;}
       move.push_back(row);
    }
 }
 int lookup(Key s) const {int k=0;for(int p:slot)k=k*24+((s>>(5*p))&31);return index.at(k);}
};
struct Cross {
 Project c,e;
 std::array<std::vector<uint8_t>,4> D;
 Cross(const int* cs,int nc,const int* es,int ne,const int* T,const int* start):c(cs,nc,T,start),e(es,ne,T,start){
  int E=e.move.size(),N=c.move.size()*E;
  std::vector<int> q(N);
  for(int g=0;g<4;g++){
    auto& d=D[g]; d.assign(N,255);d[0]=0;int count=1;q[0]=0;
    for(int head=0;head<count;head++){
      int id=q[head], i=id/E,j=id%E;
      for(int a=0;a<6;a++)if(a%3!=1||(g&(1<<(a/3)))){
        int next=c.move[i][a]*E + e.move[j][a];
        if(d[next]==255){d[next]=d[id]+1;q[count++]=next;}
      }
    }
  }
 }
};
using Tables = std::vector<Cross>;
extern "C" void* new_tables(){ return new Tables; }
extern "C" void free_tables(void* p){delete static_cast<Tables*>(p);}
extern "C" size_t add(void* table,const int* cs,int nc,const int* es,int ne,const int* T,const int* start){
 auto& factors=*static_cast<Tables*>(table);
 factors.emplace_back(cs,nc,es,ne,T,start);return factors.back().D[0].size();
}
extern "C" void features(void* table,const Key* boards,const uint8_t *groups,int n,uint8_t* out){
 auto& factors=*static_cast<Tables*>(table);
 const int P=factors.size();
 for(int p=0;p<P;p++){
  auto& f=factors[p];int E=f.e.move.size();
  for(int i=0;i<n;i++){
   int c=f.c.lookup(boards[i]),e=f.e.lookup(boards[i]); auto& d=f.D[groups[i]];
   for(int a=0;a<6;a++){int ca=f.c.move[c][a],ea=f.e.move[e][a];
    int base=((i*6+a)*7)*P+p;
    out[base]=d[ca*E+ea];
    for(int b=0;b<6;b++)out[base+(b+1)*P]=d[f.c.move[ca][b]*E+f.e.move[ea][b]];
   }
  }
 }
}
