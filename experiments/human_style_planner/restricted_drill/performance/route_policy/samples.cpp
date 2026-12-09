// Visit positions along supplied training witnesses. The oracle is used for labels only.
#include "deeper_labels.cpp"

extern "C" void path_states(Key state, const uint8_t* route, int size, Key* out) {
    for (int i=0; i<size; ++i) {
        out[i]=state;
        state=step(state,route[i]);
    }
}
extern "C" void certify_rows(const Key* states,const uint8_t* rules,const uint8_t* depths,int size,uint8_t* child) {
    for (int i=0; i<size; ++i) {
        for (int a=0; a<6; ++a) {
            int value=255;
            if (enabled(rules[i],a)) {
                const int d=depths[i];
                // Neighbors in a reversible unit-cost graph have distance in [d-1,d+1].
                value=exact_new(step(states[i],a),rules[i],d);
                if(value<0)value=d+1;
            }
            child[6*i+a]=value;
        }
    }
}
