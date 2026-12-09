#include <algorithm>
#include <cstdint>
#include <vector>

static inline int status(int color, int goal) {
    return color == goal ? 0 : ((color / 2 == goal / 2) ? 1 : 2);
}

static inline int pair_kind(int anchor, int neighbor, int goal) {
    if (anchor == goal) return neighbor == goal ? 0 : 1;
    if (neighbor == goal) return 2;
    return anchor == neighbor ? 3 : 4;
}

extern "C" void messages(int batch, int n, int moves, int degree_max,
                         const uint8_t *states, const uint8_t *goal,
                         const int16_t *degree, const int16_t *neighbors,
                         const int32_t *edge_offsets, const int16_t *triples,
                         const int32_t *active_offsets, const int16_t *active,
                         float *out) {
    std::vector<int> context(n);
    for (int b = 0; b < batch; b++) {
        auto s = states + b*n;
        for (int u = 0; u < n; u++) {
            int agree = 0;
            for (int j = 0; j < degree[u]; j++)
                agree += s[neighbors[u*degree_max+j]] == s[u];
            context[u] = 2*agree >= degree[u] ? 25 : 0;
        }
        for (int a = 0; a < moves; a++) {
            float *f = out + (b*moves+a)*59;
            std::fill(f, f+59, 0);
            for (int e = edge_offsets[a]; e < edge_offsets[a+1]; e++) {
                int u = triples[3*e], v = triples[3*e+1], w = triples[3*e+2];
                int p = pair_kind(s[u], s[v], goal[u]);
                int q = pair_kind(s[u], s[w], goal[u]);
                f[context[u] + 5*p + q]++;
            }
            for (int e = active_offsets[a]; e < active_offsets[a+1]; e++) {
                int v = active[2*e], w = active[2*e+1];
                f[50 + 3*status(s[v],goal[v]) + status(s[w],goal[v])]++;
            }
            float ed = 1.f/(edge_offsets[a+1]-edge_offsets[a]);
            float ad = 1.f/(active_offsets[a+1]-active_offsets[a]);
            for (int k = 0; k < 50; k++) f[k] *= ed;
            for (int k = 50; k < 59; k++) f[k] *= ad;
        }
    }
}
