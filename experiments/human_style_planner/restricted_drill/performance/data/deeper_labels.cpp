// Compile beside restriction.cpp from the reference drill. The full reverse tables supply evaluation labels only.
#include "restriction.cpp"
// A shortest path to the goal enters a complete reverse ball at its outermost layer.
// An immediate inverse and redundant same-face commands can be pruned on such a path.
static int reach(Key s,int g,int left,int prior,int repeated) {
    auto it=dist[g].find(s);
    if(it!=dist[g].end())return it->second;
    if(!left)return 100;
    const int radius=g==3?11:13;
    if(std::max(simple[g][0].at(s&corner_mask),simple[g][1].at(s&edge_mask))>radius+left)return 100;
    int best=100;
    for(int a=0;a<6;a++)if(enabled(g,a)){
        bool same=prior>=0&&a/3==prior/3;
        if(same&&(enabled(g,3*(a/3)+1)||a!=prior||a%3!=0||repeated>=2))continue;
        best=std::min(best,1+reach(step(s,a),g,left-1,a,same?repeated+1:1));
        if(best<=radius+left)break;
    }
    return best;
}
extern "C" int exact_new(Key s,int g,int max_distance){
    auto it=dist[g].find(s);if(it!=dist[g].end())return it->second;
    const int radius=g==3?11:13;
    for(int n=1;n<=max_distance-radius;n++){
        int d=reach(s,g,n,-1,0);if(d<100)return d;
    }
    return -1;
}
extern "C" void get_new(Key s,int g,int d,unsigned char* y,unsigned char* tape){
    for(int a=0;a<6;a++)y[a]=enabled(g,a)&&exact_new(step(s,a),g,d-1)==d-1;
    for(int depth=d;depth>0;--depth){
        bool ok=false;
        for(int a=0;a<6;a++)if(enabled(g,a)&&exact_new(step(s,a),g,depth-1)==depth-1){
            s=step(s,a);*tape++=a;ok=true;break;}
        if(!ok)std::abort();
    }
    if(s!=solved)std::abort();
}
