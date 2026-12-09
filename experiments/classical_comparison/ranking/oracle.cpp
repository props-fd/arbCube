// Exact, unpruned bidirectional action labeling for the side-three 4D puzzle.
// State hashes prefilter comparisons. Every hit is checked on all 216 stickers.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
#ifndef PUZZLE_STICKERS
#define PUZZLE_STICKERS 216
#endif
#ifndef PUZZLE_MOVES
#define PUZZLE_MOVES 48
#endif
constexpr int N = PUZZLE_STICKERS, M = PUZZLE_MOVES, R = 3;
using Perm = std::array<uint8_t, N>;
struct Hash {
    size_t operator()(const Perm& a) const {
        uint64_t h=1469598103934665603ULL;
        for (auto x:a) h=(h^x)*1099511628211ULL;
        return h;
    }
};
struct Node { Perm gather; uint64_t first; };
struct Goal { Perm colors; int depth; };
struct Oracle {
    std::array<std::vector<Node>,R+1> layers;
    std::unordered_multimap<uint64_t,Goal> goals;
    std::array<int,32> probes;
    uint64_t hash(const Perm& c) const {
        uint64_t h=1469598103934665603ULL;
        for (auto i:probes) h=(h^c[i])*1099511628211ULL;
        return h;
    }
    Oracle(const uint8_t* gen,const uint8_t* solved) {
        for(int i=0;i<int(probes.size());++i) probes[i]=(7+83*i)%N;
        Perm id{};
        std::iota(id.begin(),id.end(),0);
        layers[0].push_back({id,0});
        std::unordered_set<Perm,Hash> seen{id};
        for(int depth=1;depth<=R;++depth) {
            std::unordered_map<Perm,uint64_t,Hash> next;
            for(const auto& p:layers[depth-1]) {
                for(int m=0;m<M;++m) {
                    Perm child{};
                    for(int i=0;i<N;++i) child[i]=p.gather[gen[m*N+i]];
                    if(!seen.count(child)) next[child] |= depth==1 ? (uint64_t(1)<<m) : p.first;
                }
            }
            for(const auto& child:next) { layers[depth].push_back({child.first, child.second}); seen.insert(child.first); }
        }
        std::unordered_set<Perm,Hash> distinct;
        for(int d=0;d<=R;++d) for(const auto& p:layers[d]) {
            Perm c{};
            for(int i=0;i<N;++i) c[i]=solved[p.gather[i]];
            if(distinct.insert(c).second) goals.emplace(hash(c),Goal{c,d});
        }
    }
    std::pair<int,uint64_t> solve(const uint8_t* state,int upper) const {
        int best=upper+1;
        uint64_t good=0;
        // Each geodesic of length 4--6 meets the goal radius-3 ball
        // after precisely d-3 turns, so no deeper prefix can introduce an optimal first turn.
        for(int pre=0;pre<=std::max(1,upper-R) && pre<=R;++pre) {
            if(pre>std::max(1,best-R)) break;
            for(const auto& p:layers[pre]) {
                uint64_t key=1469598103934665603ULL;
                for(auto i:probes) key=(key^state[p.gather[i]])*1099511628211ULL;
                auto hits=goals.equal_range(key);
                for(auto it=hits.first;it!=hits.second;++it) {
                    const auto& goal=it->second;
                    int cost=pre+goal.depth;
                    if(cost>best || cost>upper) continue;
                    int i=0;
                    while(i<N && state[p.gather[i]]==goal.colors[i]) ++i;
                    if(i!=N) continue;
                    if(cost<best) { best=cost;good=0; }
                    if(pre) good|=p.first;
                }
            }
        }
        return {best,good};
    }
};
}
extern "C" {
void* make_oracle(const uint8_t* gen,const uint8_t* goal) { return new Oracle(gen,goal); }
void oracle_label(void* obj,const uint8_t* state,int upper,int* depth,uint64_t* good) {
    auto result=static_cast<Oracle*>(obj)->solve(state,upper);
    *depth=result.first;*good=result.second;
}
int oracle_size(void* obj,int d) { auto *o=static_cast<Oracle*>(obj);return d<0 ? int(o->goals.size()):int(o->layers[d].size()); }
}
