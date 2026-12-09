#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

using Key = uint64_t;
using Transition = std::array<std::array<int,32>,6>;
static std::array<Transition,11> t;
static Key solved;
static constexpr Key corner_mask = (Key(1) << 25) - 1;
static constexpr Key edge_mask = (Key(1) << 55) - 1 - corner_mask;
using Table = std::unordered_map<Key,uint8_t>;
static Table dist[4], simple[4][2];
static const int inv[6]={2,1,0,5,4,3};

static inline bool enabled(int g,int m) {
    return m % 3 != 1 || ((g >> (m/3)) & 1);
}
// Five corners and six edges determine the two missing active cubies by the
// permutation and orientation constraints; the other cubies never move.
static inline Key step(Key s,int m,int start=0,int end=11) {
    Key k=0;
    for(int i=start;i<end;i++) k |= Key(t[i][m][(s >> (5*i)) & 31]) << (5*i);
    return k;
}
static void visit(Table& d, int g, int start, int end, int cap, Key root, int reserve) {
    d.clear(); d.reserve(reserve);
    std::vector<Key> q{root}; d.emplace(root,0);
    size_t head=0, last=1;
    for(int level=1;level<=cap && head<last;level++) {
        while(head<last) {
            Key s=q[head++];
            for(int a=0;a<6;a++) if(enabled(g,a)) {
                auto next=step(s,a,start,end);
                if(d.emplace(next,level).second) q.push_back(next);
            }
        }
        last=q.size();
    }
}
extern "C" void setup_rules(const int* a,const int* piece, int cap) {
    solved=0;
    for(int p=0;p<11;p++){
        solved|=Key(piece[p]) << (5*p);
        for(int m=0;m<6;m++) for(int i=0;i<24;i++) t[p][m][i]=a[(p*6+m)*24+i];
    }
    for(int g=0;g<4;g++) {
        visit(simple[g][0],g,0,5,100,solved & corner_mask,200000);
        visit(simple[g][1],g,5,11,100,solved & edge_mask,350000);
        visit(dist[g],g,0,11,g==3?std::min(cap,11):cap,solved,g==3?600000:1000000);
    }
}
extern "C" int count_boards(){return dist[3].size();}
extern "C" int collect(uint64_t* out,uint8_t* depth){
    int n=0;
    for(auto p:dist[3]){
        if(p.second<7) continue;
        int d[4]; bool all=true;
        for(int g=0;g<4;g++) {
            auto it=dist[g].find(p.first); if(it==dist[g].end()) {all=false; break;}
            d[g]=it->second;
        }
        if(!all) continue;
        out[n]=p.first; for(int g=0;g<4;g++) depth[4*n+g]=d[g];
        n++;
    }
    return n;
}
extern "C" void observation(const uint64_t* board, int n, uint8_t* x, uint8_t* y) {
    for(int i=0;i<n;i++) for(int g=0;g<4;g++){
        int best=dist[g].at(board[i]);
        for(int m=0;m<6;m++) {
            Key a=step(board[i],m); auto it=dist[g].find(a);
            *y++ = enabled(g,m) && it!=dist[g].end() && it->second==best-1;
            for(int c=-1;c<6;c++){
                bool valid=enabled(g,m) && (c<0 || (enabled(g,c) && c!=inv[m]));
                Key b=c<0?a:step(a,c);
                *x++ = valid?simple[g][0].at(b & corner_mask):255;
                *x++ = valid?simple[g][1].at(b & edge_mask):255;
            }
        }
    }
}
extern "C" int solve_board(uint64_t board,int g,uint8_t* moves){
    int len=0;
    while(board!=solved) {
        int d=dist[g].at(board); bool taken=false;
        for(int m=0;m<6;m++) if(enabled(g,m)){
            Key s=step(board,m); auto it=dist[g].find(s);
            if(it!=dist[g].end() && it->second==d-1) {
                moves[len++]=m; board=s; taken=true; break;
            }
        }
        if(!taken) return -1;
    }
    return len;
}
extern "C" uint64_t next_board(uint64_t board,int move){return step(board,move);}
extern "C" void visited_observations(const uint64_t* board, const uint8_t* group, int n, uint8_t* output){
    for(int i=0;i<n;i++) for(int m=0;m<6;m++){
        int g=group[i]; Key a=step(board[i],m);
        for(int c=-1;c<6;c++){
            bool valid=enabled(g,m)&&(c<0||(enabled(g,c)&&c!=inv[m]));
            Key b=c<0?a:step(a,c);
            *output++=valid?simple[g][0].at(b&corner_mask):255;
            *output++=valid?simple[g][1].at(b&edge_mask):255;
        }
    }
}
extern "C" void successors(const uint64_t* board,int n,uint64_t* out){
    for(int i=0;i<n;i++) for(int m=0;m<6;m++) *out++=step(board[i],m);
}

// Complete an out-of-table live query with IDA* and the original reverse-BFS ball.
// The inverse user scramble supplies a guaranteed finite upper bound. All moves are
// reversible. Immediate inverses and noncanonical same-face turns can be omitted.
static bool exact_route(Key board, int grammar, int left, int previous, int run,
                        uint8_t* route, int& length, uint64_t& expanded) {
    const auto& database = dist[grammar];
    auto known = database.find(board);
    if(known != database.end()){
        if(known->second > left) return false;
        length = solve_board(board, grammar, route);
        return length >= 0;
    }
    const int radius = grammar == 3 ? 11 : 13;
    int bound = std::max({radius + 1,
                         int(simple[grammar][0].at(board & corner_mask)),
                         int(simple[grammar][1].at(board & edge_mask))});
    if(bound > left) return false;
    ++expanded;
    for(int m = 0; m < 6; ++m) {
        if(!enabled(grammar,m)) continue;
        const bool same = previous >= 0 && previous/3 == m/3;
        // With no half-turn command, "X X" is the canonical form of "X' X'".
        if(same && (enabled(grammar,3*(m/3)+1) || m != previous || m%3 != 0 || run >= 2))
            continue;
        int suffix = 0;
        if(exact_route(step(board,m), grammar, left-1, m, same ? run+1 : 1,
                       route+1, suffix, expanded)) {
            route[0] = static_cast<uint8_t>(m);
            length = 1 + suffix;
            return true;
        }
    }
    return false;
}
extern "C" int known_distance(uint64_t board, int grammar) {
    auto it = dist[grammar].find(board);
    return it == dist[grammar].end() ? -1 : int(it->second);
}
extern "C" int exact_fallback(uint64_t board, int grammar, int feasible_length,
                               uint8_t* route, uint64_t* expanded) {
    *expanded = 0;
    for(int limit = 0; limit <= feasible_length; ++limit) {
        int length = 0;
        if(exact_route(board, grammar, limit, -1, 0, route, length, *expanded)) return length;
    }
    return -1;
}
