"""Produce exact child distances and two-turn relaxed observations on training-root continuations."""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
CPP = r'''
extern "C" void qrows(const uint64_t* board,const uint8_t* groups,int n,uint8_t* q){
    for (int i=0;i<n;i++) {
        int g=groups[i]; auto root=dist[g].find(board[i]);
        for(int m=0;m<6;m++){
            int result=255;
            if(enabled(g,m) && root!=dist[g].end()){
                auto z=dist[g].find(step(board[i],m));
                result=z!=dist[g].end() ? z->second : root->second+1;
            }
            *q++=result;
        }
    }
}
'''

def bank_for(drill):
    sys.path.insert(0,str(drill))
    from prepare import transitions, INT, KEY, UINT
    source=(drill/'restriction.cpp').read_text()+CPP
    sha=hashlib.sha256(source.encode()).hexdigest()[:15]
    cache=Path(tempfile.gettempdir())/('arb-qrows-'+sha)
    cache.mkdir(exist_ok=True)
    binary=cache/'rules.so'
    if not binary.exists():
        with tempfile.TemporaryDirectory(dir=cache) as td:
            src=Path(td)/'rules.cpp'; src.write_text(source)
            so=Path(td)/'r.so'
            subprocess.run(['c++','-std=c++17','-shared','-fPIC','-O3',str(src),'-o',str(so)],check=True)
            so.replace(binary)
    bank=C.CDLL(str(binary))
    bank.setup_rules.argtypes=[INT,INT,C.c_int]
    trans,home=transitions(drill.parent)
    bank.setup_rules(trans,home,13)
    bank.visited_observations.argtypes=[KEY,UINT,C.c_int,UINT]
    bank.successors.argtypes=[KEY,C.c_int,KEY]
    bank.qrows.argtypes=[KEY,UINT,C.c_int,UINT]
    bank.next_board.argtypes=[C.c_uint64,C.c_int]
    bank.next_board.restype=C.c_uint64
    goal=sum(int(v)<<(5*j) for j,v in enumerate(home))
    return bank,goal

def make_split(bank, rows, blocked, train):
    b,g=[],[]
    for i,board in enumerate(rows['board']):
        for grammar in range(4):
            root=int(board)
            b.append(root);g.append(grammar)
            if train:
                for move in rows['routes'][i,grammar,:int(rows['d'][i,grammar])-1]:
                    root=bank.next_board(root,int(move))
                    b.append(root);g.append(grammar)
    bid=np.asarray(b,np.uint64); gr=np.asarray(g,np.uint8)
    h,ix=np.unique(bid*16+gr,return_index=True);bid=bid[ix];gr=gr[ix]
    if train:
        nb=np.empty((len(bid),6),np.uint64);bank.successors(bid,len(bid),nb)
        prohibited=np.array(sorted(blocked),np.uint64)
        # Exclude any held-out parent and any decision that could directly supervise a held-out child's distance.
        keep=~np.isin(bid,prohibited)&~np.isin(nb,prohibited).any(1)
        bid,gr=bid[keep],gr[keep]
    x=np.empty((len(bid),6,7,2),np.uint8)
    bank.visited_observations(bid,gr,len(bid),x)
    q=np.empty((len(bid),6),np.uint8);bank.qrows(bid,gr,len(bid),q)
    assert np.all((q!=255)==(x[:,:,0,0]!=255))
    assert (q<255).any(1).all()
    return dict(board=bid,grammar=gr,x=x,q=q)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--drill',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); a.out.mkdir(exist_ok=True,parents=True)
    bank,goal=bank_for(a.drill)
    data={s:np.load(a.drill/'dataset'/f'{s}.npz') for s in ('train','validation','test')}
    blocked=set(map(int,np.concatenate([data['validation']['board'],data['test']['board']])))
    for name in ('train','validation'):
        source={k:data[name][k] for k in ('board','routes','d')}
        rows=make_split(bank,source,blocked,name=='train')
        np.savez_compressed(a.out/(name+'.npz'),**rows)
        print(name,rows['q'].shape,'dist',np.bincount(rows['q'].min(1)+1),flush=True)
