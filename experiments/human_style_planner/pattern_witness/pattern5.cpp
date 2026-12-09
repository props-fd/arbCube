// Six five-piece pattern databases on the observed oriented cubies.
#include <array>
#include <vector>
#include <algorithm>
#include <cstdint>

constexpr int R=24, R2=576, R3=13824, SIZE=7962624;
static int turn[6][18][R];
static std::array<std::array<int,5>,6> members;
static std::array<std::vector<uint8_t>,6> table;

static int key(const int* state, const std::array<int,5>& group) {
    int result=0;
    for(int piece:group) result=result*R+state[piece];
    return result;
}

extern "C" void initialize(const int* transitions, const int* goal, const uint8_t* loaded) {
    for(int i=0;i<6;i++)
        for(int m=0;m<18;m++)
            for(int p=0;p<R;p++)
                turn[i][m][p]=transitions[(i*18+m)*R+p];
    for(int omit=0;omit<6;omit++) {
        auto& group=members[omit];
        int p=0;
        for(int i=0;i<6;i++) if(i!=omit) group[p++]=i;
        auto& dist=table[omit];
        if(loaded) {
            dist.assign(loaded+omit*SIZE,loaded+(omit+1)*SIZE);
            continue;
        }
        dist.assign(SIZE,255);
        std::vector<std::array<int,18>> lo(R3), hi(R2);
        for(int m=0;m<18;m++) {
            for(int k=0;k<R2;k++)
                hi[k][m]=(turn[group[0]][m][k/R]*R+turn[group[1]][m][k%R])*R3;
            for(int k=0;k<R3;k++)
                lo[k][m]=(turn[group[2]][m][k/R2]*R+turn[group[3]][m][k/R%R])*R+turn[group[4]][m][k%R];
        }
        std::vector<int> queue;
        queue.reserve(SIZE);
        int root=key(goal,group);
        dist[root]=0;
        queue.push_back(root);
        for(size_t head=0;head<queue.size();head++) {
            int k=queue[head], next=dist[k]+1;
            auto& a=hi[k/R3];
            auto& b=lo[k%R3];
            for(int m=0;m<18;m++) {
                int child=a[m]+b[m];
                if(dist[child]==255) {
                    dist[child]=next;
                    queue.push_back(child);
                }
            }
        }
    }
}

extern "C" void save(uint8_t* dst) {
    for(int i=0;i<6;i++) std::copy(table[i].begin(),table[i].end(),dst+i*SIZE);
}

static void distances(const int* state,uint8_t* output) {
    for(int i=0;i<6;i++) output[i]=table[i][key(state,members[i])];
}

extern "C" void features(const int* states,int n,uint8_t* output) {
    for(int i=0;i<n;i++) {
        const int* state=states+i*6;
        for(int m=0;m<18;m++) {
            int child[6], grand[6];
            for(int j=0;j<6;j++) child[j]=turn[j][m][state[j]];
            distances(child,output); output+=6;
            // Include only the 15 legal non-redundant second candidates.
            for(int offset=1;offset<6;offset++) for(int power=0;power<3;power++) {
                int second=3*((m/3+offset)%6)+power;
                for(int j=0;j<6;j++) grand[j]=turn[j][second][child[j]];
                distances(grand,output); output+=6;
            }
        }
    }
}
