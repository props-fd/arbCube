#include "restriction.cpp"

// Build only the two independent component-distance tables. The production feature
// path never constructs a combined full-cube distance table.
extern "C" void init_macro(const int* a,const int* piece){
    solved=0;
    for(int p=0;p<11;p++) {
        solved|=Key(piece[p]) << (5*p);
        for(int m=0;m<6;m++) for(int i=0;i<24;i++) t[p][m][i]=a[(p*6+m)*24+i];
    }
    for(int g=0;g<4;g++) {
        visit(simple[g][0],g,0,5,100,solved & corner_mask,200000);
        visit(simple[g][1],g,5,11,100,solved & edge_mask,350000);
    }
}

extern "C" void macro_x(const Key* board,const uint8_t* grammar,int n,uint8_t* out){
    const int nodes=240;
    Key path[nodes];
    for(int i=0;i<n;i++){
        const int g=grammar[i];
        for(int j=0;j<nodes;j++){
            int parent=j<6 ? -1:(j-6)/3;
            int first=j<6 ? j : j<24?(j-6)/3:j<78?(j-24)/9:(j-78)/27;
            int level=j<6 ? 0:j<24?1:j<78?2:3;
            int face=(first/3)^(level%2);
            Key s=step(parent<0?board[i]:path[parent],3*face+j%3);
            path[j]=s;
            *out++=simple[g][0].at(s & corner_mask);
            *out++=simple[g][1].at(s & edge_mask);
        }
    }
}
