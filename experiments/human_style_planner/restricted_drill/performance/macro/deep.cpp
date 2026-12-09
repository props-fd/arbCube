#include "macro.cpp"
#include <chrono>
#include <cmath>
static constexpr int nw=3;
static constexpr float weights[nw]={0,.25,.5};
struct Costs {float s[nw];};
static Costs lower(Key state,int g) {
    int a=simple[g][0].at(state&corner_mask);
    int b=simple[g][1].at(state&edge_mask);
    Costs c;
    for(int i=0;i<nw;i++) c.s[i]=std::max(a,b)+weights[i]*std::min(a,b);
    return c;
}
static Costs exact_backup(Key state,int g,int face,int left,Costs own){
    if(left<=0||state==solved)return own;
    Costs best{{100,100,100}};
    for(int k=0;k<3;k++){
        int m=3*face+k;
        Key s=step(state,m);
        Costs child=exact_backup(s,g,1-face,left-1,lower(s,g));
        for(int i=0;i<nw;i++)best.s[i]=std::min(best.s[i],child.s[i]+(enabled(g,m)?1.f:2.f));
    }
    for(int i=0;i<nw;i++)best.s[i]=std::max(best.s[i],own.s[i]);
    return best;
}
extern "C" void deep_x(const Key* b,const uint8_t* grammar,int n,int depth,float* output){
    for(int i=0;i<n;i++){
        const int g=grammar[i];
        for(int a=0;a<6;a++){
            Key s=step(b[i],a);
            auto l=lower(s,g);
            auto d=exact_backup(s,g,1-a/3,depth-1,l);
            for(int w=0;w<nw;w++){
                *output++=d.s[w]+(enabled(g,a)?1:2);
                *output++=l.s[w];
            }
        }
    }
}
