// Contact messages for the physical corner / edge-midpoint graph of a twisty hypercube.
#include <algorithm>
#include <cstdint>
#include <vector>

extern "C" void contacts(
    int batches, int nodes, int moves, int group, int identity, int direct_edges,
    const int* edges, const int* degrees, const int* sizes, const int* item,
    const int* rotate, const int8_t* distance, const int16_t* frames,
    int histograms, float* output) {
    const int contacts_per_move = sizes[0]+sizes[1]+sizes[2];
    const int stride = histograms ? 225 : 6;
    std::vector<int> context(nodes);
    for (int b = 0; b < batches; ++b) {
        const auto* pose = frames + b*nodes;
        if (histograms) {
            std::fill(context.begin(), context.end(), 0);
            for (int e = 0; e < direct_edges; ++e) {
                int u=edges[2*e], v=edges[2*e+1];
                context[u] += pose[u] == pose[v];
            }
            for (int u=0; u<nodes; ++u)
                context[u] = context[u] == 0 ? 0 : (2*context[u] >= degrees[u] ? 2 : 1);
        }
        for (int m=0; m<moves; ++m) {
            const int* rotation = rotate + m*group;
            const int* cut = item+3*m*contacts_per_move;
            float* dst = output + (b*moves+m)*stride;
            for (int r=0;r<3;++r) {
                int progress=0, repairs=0;
                for (int e=0;e<sizes[r];++e,cut+=3) {
                    int u=cut[0], v=cut[1], s=cut[2];
                    int a=r==0?identity:pose[v];
                    int old=std::min<int>(distance[a*group+pose[u]],4);
                    int next=std::min<int>(distance[a*group+rotation[pose[s]]],4);
                    if (histograms) {
                        int h=r==0 ? context[s] : std::max(context[v],context[s]);
                        ++dst[r*75+3*(5*old+next)+h];
                    } else {
                        progress+=old-next;
                        repairs+=(next==0)-(old==0);
                    }
                }
                if (histograms) {
                    for (int f=0;f<75;++f) dst[r*75+f]/=static_cast<float>(sizes[r]);
                } else {
                    dst[r]=progress/static_cast<float>(sizes[r]);
                    dst[3+r]=repairs/static_cast<float>(sizes[r]);
                }
            }
        }
    }
}

// Scalar move-node readout with learned per-edge potentials. We can sum directly.
extern "C" void learned_contacts(
    int batches, int nodes, int moves, int group, int identity, int direct_edges,
    const int* edges, const int* degrees, const int* sizes, const int* item,
    const int* rotate, const int8_t* distance, const int16_t* frames,
    const float* weights, float* output) {
    const int contacts_per_move = sizes[0]+sizes[1]+sizes[2];
    std::vector<int> context(nodes);
    for (int b=0; b<batches; ++b) {
        const auto* pose=frames+b*nodes;
        std::fill(context.begin(),context.end(),0);
        for (int e=0;e<direct_edges;++e)
            context[edges[2*e]] += pose[edges[2*e]] == pose[edges[2*e+1]];
        for (int u=0;u<nodes;++u)
            context[u]=context[u]==0 ? 0 : (2*context[u]>=degrees[u]?2:1);
        for (int m=0;m<moves;++m) {
            const int* rot=rotate+m*group;
            const int* cut=item+3*m*contacts_per_move;
            float total=0;
            for (int r=0;r<3;++r) {
                float val=0;
                for (int e=0;e<sizes[r];++e,cut+=3) {
                    int u=cut[0],v=cut[1],s=cut[2];
                    int a=r==0?identity:pose[v];
                    int old=std::min<int>(distance[a*group+pose[u]],4);
                    int next=std::min<int>(distance[a*group+rot[pose[s]]],4);
                    int h=r==0?context[s]:std::max(context[v],context[s]);
                    val+=weights[75*r+3*(5*old+next)+h];
                }
                total+=val/sizes[r];
            }
            output[b*moves+m]=total;
        }
    }
}
