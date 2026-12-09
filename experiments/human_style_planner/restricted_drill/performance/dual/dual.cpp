// Uses only independent corner and edge transitions. No full-cube distance table.
#include <array>
#include <vector>
#include <cstdint>
#include <unordered_map>
#include <stdexcept>
using K=uint64_t;
using T=std::array<std::array<int,24>,6>;
static std::array<T,11> t;
static std::array<int,6> inv{2,1,0,5,4,3};
static int lo[2]={0,5}, hi[2]={5,11};
static K mask[2]={(1ULL<<25)-1,((1ULL<<55)-1)^((1ULL<<25)-1)};
static K goal;
struct Group {
    std::unordered_map<K,int> index;
    std::vector<K> keys;
    std::vector<int> inverse;
    std::vector<std::array<int,6>> moves;
    std::array<std::vector<uint8_t>,4> d;
} groups[2];
static bool legal(int g,int m){return m%3!=1 || (g&(1<<(m/3)));}
static K step(K k,int a,int c){
    K out=0;
    for(int i=lo[c];i<hi[c];++i)out |= K(t[i][a][(k>>(5*i))&31])<<(5*i);
    return out;
}
extern "C" void init(const int* transition,const int* pieces){
    goal=0;for(int p=0;p<11;p++){goal|=K(pieces[p])<<(p*5);
        for(int a=0;a<6;a++)for(int v=0;v<24;v++)t[p][a][v]=transition[(p*6+a)*24+v];}
    for(int c=0;c<2;c++){
        auto& g=groups[c];g=Group{};K start=goal&mask[c];
        g.index.emplace(start,0);g.keys.push_back(start);
        std::vector<int> parent{-1}, action{-1};
        for(size_t i=0;i<g.keys.size();++i){
            std::array<int,6> row;
            for(int a=0;a<6;a++){K s=step(g.keys[i],a,c);
                auto u=g.index.emplace(s,g.keys.size());
                if(u.second){g.keys.push_back(s);parent.push_back(i); action.push_back(a);}
                row[a]=u.first->second;
            }
            g.moves.push_back(row);
        }
        for(int i=0;i<(int)g.keys.size();++i){int j=0;
            for(int v=i;v>0;v=parent[v])j=g.moves[j][inv[action[v]]];
            g.inverse.push_back(j);}
        for(int i=0;i<(int)g.keys.size();++i)if(g.inverse[g.inverse[i]]!=i)throw std::logic_error("inverse");
        for(int rule=0;rule<4;++rule){auto& d=g.d[rule];d.assign(g.keys.size(),255); d[0]=0;std::vector<int> q{0};
            for(size_t j=0;j<q.size();++j){int s=q[j];for(int a=0;a<6;a++)if(legal(rule,a)){
                int v=g.moves[s][a];if(d[v]==255){d[v]=d[s]+1;q.push_back(v);}}}
            for(int i=0;i<(int)d.size();++i)if(d[i]!=d[g.inverse[i]])throw std::logic_error("distance symmetry");
        }
    }
}
extern "C" void observe(const K* keys,const uint8_t* rules,int n,uint8_t* out) {
    // [board, first move, context, 2]. The first 7 entries are forward observations.
    // The remaining 42 are a goal-side two-ply tree conditional on the first move.
    for(int i=0;i<n;i++)for(int a=0;a<6;a++)for(int c=0;c<2;c++){
        auto& g=groups[c];int rule=rules[i];int s=g.index.at(keys[i]&mask[c]);int v=g.moves[s][a];
        auto set=[&](int pos,int dist){out[((i*6+a)*49+pos)*2+c]=dist;};
        set(0,legal(rule,a)?g.d[rule][v]:255);
        for(int b=0;b<6;b++){
            set(1+b,legal(rule,a)&&legal(rule,b)&&b!=inv[a]?g.d[rule][g.moves[v][b]]:255);
            int u=g.moves[g.inverse[v]][b];int j=7+7*b;
            bool ok=legal(rule,a)&&legal(rule,b);
            set(j,ok?g.d[rule][u]:255);
            for(int d=0;d<6;d++) set(j+1+d,ok&&legal(rule,d)&&d!=inv[b]?g.d[rule][g.moves[u][d]]:255);
        }
    }
}
