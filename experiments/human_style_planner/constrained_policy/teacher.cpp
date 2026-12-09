
// This file is compiled after pattern_witness/pattern5.cpp, sharing its exact lower-bound tables.
static bool can_finish(const int* state, int remaining, int previous) {
    uint8_t pattern[6];
    distances(state, pattern);
    const int lower = *std::max_element(pattern, pattern+6);
    if (lower > remaining) return false;
    if (lower == 0) return true;
    for (int a=0; a<18; ++a) {
        const int face=a/3;
        if (face==previous || (previous>=3 && face==previous-3)) continue;
        int child[6];
        for (int j=0;j<6;++j) child[j]=turn[j][a][state[j]];
        if (can_finish(child,remaining-1,face)) return true;
    }
    return false;
}

extern "C" void child_targets(const int* states, const uint8_t* depth, int count, uint8_t* out) {
    for(int i=0;i<count;++i) for(int a=0;a<18;++a) {
        int child[6];
        for(int j=0;j<6;++j) child[j]=turn[j][a][states[i*6+j]];
        // Adjacent distances can differ by at most one in the undirected face-turn graph.
        const int d=depth[i];
        *out++ = (d>0 && can_finish(child,d-1,-1)) ? d-1 : can_finish(child,d,-1) ? d : d+1;
    }
}
