#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

// Study convention: 80 visible cubies on a 4D side-three puzzle.
namespace {
constexpr int pieces = 80, max_degree = 8, channels = 5, max_moved = 27;
constexpr int groups = 5 * 8 * 3;
struct Graph {
    const int32_t* pose_slot;
    const int16_t* single_distance;
    const int32_t* type;
    const int32_t* adjacent;
    int nposes;
};
}

extern "C" void* create_graph(const int32_t* slots, const int16_t* distances,
                               const int32_t* type, const int32_t* neighbor, int nposes) {
    return new Graph{slots, distances, type, neighbor, nposes};
}

extern "C" void delete_graph(void* p) { delete static_cast<Graph*>(p); }

template<bool Emit>
void messages(Graph& g, int size, const int16_t* pose, const int16_t* next,
              const int16_t* child_distance, const float* w, int16_t* indices, double* out) {
    int location[pieces], occupant[pieces], before[pieces], mean_dist[pieces];
    int neighbors[pieces][max_degree];
    int degrees[pieces];
    for (int p=0; p<pieces; ++p) {
        location[p] = g.pose_slot[pose[p]];
        occupant[location[p]] = p;
        before[p] = g.single_distance[p*g.nposes + pose[p]];
    }
    for (int p=0; p<pieces; ++p) {
        int n=0, sum=0;
        const int32_t* adj=g.adjacent+location[p]*max_degree;
        while(n<max_degree && adj[n]>=0) {
            const int j=occupant[adj[n]];
            neighbors[p][n++]=j;
            sum+=before[j];
        }
        degrees[p]=n;
        mean_dist[p]=std::min(5, (2*sum+n)/(2*n));
    }
    for (int a=0; a<size; ++a) {
        const int16_t* after=child_distance+a*pieces;
        int n=0; double score=0;
        for(int p=0;p<pieces;++p) {
            if (next[a*pieces+p]==pose[p]) continue;
            const int delta=after[p]-before[p];
            const int base=((g.type[p]*8 + std::min(7,before[p]))*3 + delta+1);
            const int home=occupant[p];
            int sum=0;
            for(int nn=0;nn<degrees[p];++nn) {
                const int j=neighbors[p][nn];
                sum+=after[j]-before[j];
            }
            const int d=degrees[p];
            const int delta_bin=(sum>0? (2*sum>=d?4:3) : sum<0? (-2*sum>=d?0:1):2);
            const int slots[channels] = {
                1+base,
                1+groups+base*6+mean_dist[p],
                1+groups*7+base*6+std::min(5,before[home]),
                1+groups*13+base*3+after[home]-before[home]+1,
                1+groups*16+base*5+delta_bin
            };
            for(int c=0;c<channels;++c) {
                if constexpr (Emit) indices[(a*max_moved+n)*channels+c] = static_cast<int16_t>(slots[c]);
                else score+=w[slots[c]];
            }
            ++n;
        }
        if constexpr (!Emit) out[a]=-score;
    }
}

extern "C" void score_graph(void* p,int size,const int16_t* current,const int16_t* next,
                           const int16_t* distance,const float* w,double* out) {
    messages<false>(*static_cast<Graph*>(p),size,current,next,distance,w,nullptr,out);
}
extern "C" void feature_indices(void* p,int size,const int16_t* current,const int16_t* next,
                           const int16_t* distance,int16_t* ids) {
    messages<true>(*static_cast<Graph*>(p),size,current,next,distance,nullptr,ids,nullptr);
}

// Average ranks handle ties identically for classical and learned scores.
extern "C" void fractional_ranks(int n,const double* x,double* result) {
    for(int i=0; i<n; ++i) {
        int lower=0,same=0;
        for(int j=0;j<n;++j) {lower+=x[j]<x[i];same+=x[j]==x[i];}
        result[i]=lower+(same-1)*0.5;
    }
}

extern "C" void squared(int n,int width,const int16_t* x,double* result) {
    for(int a=0;a<n;++a){
        double sum=0;
        for(int j=0;j<width;++j){const int v=x[a*width+j]; sum+=v*v;}
        result[a]=sum;
    }
}
