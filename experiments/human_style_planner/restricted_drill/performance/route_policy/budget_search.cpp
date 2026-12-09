// Budgeted classical iterative deepening with admissible component distances.
#include "restriction.cpp"
#include <limits>

struct SearchState {
    int grammar;
    int visited = 0;
    int budget;
    int length = 0;
    uint8_t* tape;
};

static bool search(Key board, int remaining, int previous, int repeat, int used, SearchState& s) {
    if(s.visited >= s.budget) return false;
    ++s.visited; // one pair of component lookups per visited state
    int lower = std::max(simple[s.grammar][0].at(board & corner_mask),
                         simple[s.grammar][1].at(board & edge_mask));
    if(lower > remaining) return false;
    auto end = dist[s.grammar].find(board);
    if(end != dist[s.grammar].end()){
        if(end->second > remaining) return false;
        s.length = used + solve_board(board,s.grammar,s.tape+used);
        return true;
    }
    if(remaining <= 4) return false;
    for(int a=0;a<6 && s.visited<s.budget;++a) if(enabled(s.grammar,a)){
        bool same=previous>=0 && a/3==previous/3;
        if(same && (enabled(s.grammar,(a/3)*3+1) || a!=previous || a%3!=0 || repeat>=2))continue;
        s.tape[used]=a;
        if(search(step(board,a),remaining-1,a,same ? repeat+1 : 1,used+1,s))return true;
    }
    return false;
}
extern "C" void run_budgeted(const Key* boards,const uint8_t* grammar,const int32_t* budgets,
                            int n, int32_t* counts,int32_t* lengths,uint8_t* tapes){
    for(int i=0;i<n;++i){
        const auto b=boards[i];const int g=grammar[i];
        SearchState s{g,0,budgets[i],0,tapes+i*24};lengths[i]=-1;
        // The exact four-command endgame supplies all shorter routes in the first iteration.
        for(int limit=4;limit<=24 && s.visited<s.budget;++limit){
            if(search(b,limit,-1,0,0,s)){lengths[i]=s.length;break;}
        }
        counts[i]=s.visited;
    }
}
